"""작업과 결과를 MongoDB에 저장합니다."""
from functools import wraps
import json

from .errors import DuplicateRequest, storage_unavailable
from .records import ACTIVE, now

DATABASE = 'ksl_demo_jobs_v1'
COLLECTION = 'jobs'
KEY_INDEX = 'unique_client_request'


def storage_errors(method):
    """MongoDB 오류를 503으로 바꿉니다. 접속 주소나 인증 정보는 응답과 로그에 남기지 않습니다."""
    @wraps(method)
    def wrapped(*args, **options):
        from pymongo.errors import PyMongoError
        try:
            return method(*args, **options)
        except PyMongoError as error:
            raise storage_unavailable() from error
    return wrapped


class MongoJobStore:
    """LocalJobService가 쓰는 저장소입니다. SqliteJobStore와 같은 메서드를 가집니다."""

    name = 'mongodb'
    busy_message = '대기열이 가득 찼습니다. 같은 요청으로 잠시 후 재시도하세요.'

    def __init__(self, client, database=DATABASE, collection=COLLECTION):
        self.client = client
        self.collection = client[database][collection]
        client.admin.command('ping')
        # 같은 요청 키가 두 번 저장되지 않게 DB에서도 막습니다.
        self.collection.create_index('client_request_id', unique=True, name=KEY_INDEX)

    @storage_errors
    def check(self):
        self.client.admin.command('ping')

    def fail_unfinished(self, code):
        self.collection.update_many({'status': {'$in': list(ACTIVE)}},
                                    {'$set': {'status': 'failed', 'error_code': code, 'updated_at': now()}})

    @storage_errors
    def find(self, sequence_id):
        return self.collection.find_one({'_id': sequence_id})

    @storage_errors
    def find_key(self, client_request_id):
        return self.collection.find_one({'client_request_id': client_request_id})

    @storage_errors
    def insert(self, row):
        from pymongo.errors import DuplicateKeyError
        try:
            self.collection.insert_one(row)
        except DuplicateKeyError as error:
            raise DuplicateRequest(row['client_request_id']) from error

    @storage_errors
    def update(self, sequence_id, status, result=None, error=None):
        if result is not None:
            json.dumps(result, allow_nan=False)
        changed = self.collection.update_one(
            {'_id': sequence_id}, {'$set': {'status': status, 'updated_at': now(), 'result': result,
                                            'error_code': error}})
        if changed.matched_count != 1:
            raise RuntimeError('작업 문서를 찾을 수 없습니다.')

    def close(self):
        self.client.close()
