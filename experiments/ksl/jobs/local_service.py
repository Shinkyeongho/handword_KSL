"""서버 프로세스 안의 스레드 하나로 추론하는 작업 서비스입니다.

접수 응답은 추론이 끝나기를 기다리지 않습니다. 저장소(store), 예측기(predictor), 요청 검사(reader)를
밖에서 넣어 주므로 SQLite와 MongoDB가 같은 접수 규칙을 씁니다.
"""
from concurrent.futures import ThreadPoolExecutor
import logging
import threading

from .errors import ApiError, DuplicateRequest, storage_unavailable
from .records import new_row, public
from .requests import FeatureRequestReader, reuse

RESTARTED = 'SERVER_RESTARTED'
CAPACITY = 8


class LocalJobService:
    """단일 인스턴스 전용입니다. 여러 서버가 같은 저장소를 함께 쓰면 안 됩니다."""

    def __init__(self, store, predictor, reader=None, capacity=CAPACITY):
        self.store = store
        self.predictor = predictor
        self.reader = reader or FeatureRequestReader()
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(capacity)
        self.closed = False
        store.fail_unfinished(RESTARTED)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference')

    @property
    def storage_name(self):
        return self.store.name

    def check_storage(self):
        self.store.check()

    def get(self, sequence_id):
        row = self.store.find(sequence_id)
        if row is None:
            raise ApiError(404, 'JOB_NOT_FOUND', '해당 작업이 없습니다.')
        return public(row)

    def submit(self, payload):
        """(작업, 다시 보낸 요청인지)를 돌려줍니다."""
        request = self.reader.read(payload)
        with self.lock:
            saved = self.store.find_key(request.key)
            if saved:
                return public(reuse(saved, request)), True
            if self.closed or not self.slots.acquire(blocking=False):
                raise ApiError(503, 'QUEUE_FULL', self.store.busy_message)
            row = new_row(request)
            try:
                self.store.insert(row)
            except DuplicateRequest:
                self.slots.release()
                return self._already_saved(request)
            except Exception:
                self.slots.release()
                raise
            accepted = public(row)
            self._schedule(row['_id'], request.value)
            return accepted, False

    def _already_saved(self, request):
        """확인한 뒤 저장하기 전에 다른 곳에서 같은 키를 저장한 경우입니다."""
        saved = self.store.find_key(request.key)
        if not saved:
            raise storage_unavailable()
        return public(reuse(saved, request)), True

    def _schedule(self, sequence_id, value):
        try:
            self.executor.submit(self._run, sequence_id, value)
        except Exception as error:
            try:
                self.store.update(sequence_id, 'failed', error='SCHEDULING_FAILED')
            finally:
                self.slots.release()
            raise ApiError(503, 'SCHEDULING_FAILED', '작업 실행 예약에 실패했습니다.') from error

    def _run(self, sequence_id, value):
        try:
            self.store.update(sequence_id, 'processing')
            self.store.update(sequence_id, 'completed', result=self.predictor.predict(value))
        except Exception as error:
            self._fail(sequence_id, 'STORAGE_UNAVAILABLE' if isinstance(error, ApiError) else 'INFERENCE_FAILED')
        finally:
            self.slots.release()

    def _fail(self, sequence_id, code):
        try:
            self.store.update(sequence_id, 'failed', error=code)
        except Exception:
            logging.error('결과 저장 실패: sequence_id=%s. DB 복구 후 서버 재시작·작업 상태 확인 필요.', sequence_id)

    def close(self):
        """새 접수를 막고, 이미 받은 작업을 끝낸 뒤 저장소를 닫습니다."""
        with self.lock:
            self.closed = True
        self.executor.shutdown(wait=True)
        self.store.close()
