"""접수만 하고 추론은 별도 워커에 맡기는 작업 서비스입니다."""
import threading
import uuid

from .errors import ApiError
from .mongo_store import KEY_INDEX, storage_errors
from .records import ACTIVE, new_row, public
from .requests import reuse

JOBS = 'jobs'
MAX_ACTIVE = 256


class QueuedJobService:
    """작업, 입력, 발행 대기 기록을 한 문서로 저장합니다. 특징과 영상은 reader만 다릅니다."""

    storage_name = 'mongodb'

    def __init__(self, client, predictor, reader, publisher, database, busy_message):
        self.client = client
        self.predictor = predictor
        self.reader = reader
        self.publisher = publisher
        self.busy_message = busy_message
        self.collection = client[database][JOBS]
        self.collection.create_index('client_request_id', unique=True, name=KEY_INDEX)
        self.collection.create_index('outbox.request.published')
        self.lock = threading.Lock()
        self.closed = False

    @storage_errors
    def check_storage(self):
        self.client.admin.command('ping')

    @storage_errors
    def get(self, sequence_id):
        row = self.collection.find_one({'_id': sequence_id})
        if row is None:
            raise ApiError(404, 'JOB_NOT_FOUND', '해당 작업이 없습니다.')
        return public(row)

    @storage_errors
    def submit(self, payload):
        """(작업, 다시 보낸 요청인지)를 돌려줍니다."""
        request = self.reader.read(payload)
        with self.lock:
            saved = self._find(request)
            if saved:
                return public(reuse(saved, request)), True
            if self.closed:
                raise ApiError(503, 'SHUTTING_DOWN', '서버 종료 중입니다.')
            if self.collection.count_documents({'status': {'$in': list(ACTIVE)}}) >= MAX_ACTIVE:
                raise ApiError(503, 'QUEUE_FULL', self.busy_message)
            return self._insert(request)

    def _find(self, request):
        return self.collection.find_one({'client_request_id': request.key})

    def _insert(self, request):
        from pymongo.errors import DuplicateKeyError
        row = {**new_row(request), 'input': request.value, 'model_sha256': self.predictor.model_hash, 'attempts': 0,
               'outbox': {'request': {'event_id': str(uuid.uuid4()), 'published': False}}}
        try:
            self.collection.insert_one(row)
        except DuplicateKeyError:
            saved = self._find(request)
            if saved:
                return public(reuse(saved, request)), True
            raise
        return public(row), False

    def close(self):
        """새 접수와 발행을 멈춥니다. 보내지 못한 이벤트는 문서에 남아 다음 실행 때 이어서 보냅니다."""
        with self.lock:
            self.closed = True
        self.publisher.stop()
        self.client.close()
