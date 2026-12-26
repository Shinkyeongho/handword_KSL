"""SSH 터널 너머의 시안 DB에 로그인하고, 검사용 문서 하나로 저장·조회·수정·삭제를 확인합니다."""
from datetime import datetime, timezone
import getpass
from uuid import uuid4

from ..common.files import write_json
from ..common.folders import CODE, stamp

DATABASES = ('ksl_demo_video_jobs_aws_v1', 'ksl_demo_video_stream_stats_aws_v1')
USER = 'ksl_pipeline'
COLLECTION = '_connection_checks'
RESULT_FOLDER = CODE / 'aws_db_checks'
UNAUTHORIZED = 13
CONNECTION = {'host': '127.0.0.1', 'port': 27018, 'directConnection': True, 'serverSelectionTimeoutMS': 5000,
              'connectTimeoutMS': 5000, 'socketTimeoutMS': 10000, 'appname': 'ksl-aws-db-check'}


class MongoCheck:
    """검사 하나의 번호와 결과를 모읍니다. 비밀번호는 기록하지 않습니다."""

    def __init__(self, make_client):
        self.make_client = make_client
        self.report = {
            'run_id': str(uuid4()), 'checked_at': datetime.now(timezone.utc).isoformat(),
            'endpoint': '127.0.0.1:27018 (SSH 터널)', 'username': USER, 'checks': [],
            'scope': '인증·일회성 검사 문서 저장/조회/삭제. 파이프라인 통합 및 장기 안정성 검증 아님.'}

    @property
    def document_id(self):
        return {'_id': self.report['run_id']}

    def record(self, name, passed):
        self.report['checks'].append({'name': name, 'passed': bool(passed)})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    def anonymous_refused(self):
        from pymongo.errors import OperationFailure
        name = '비인증 데이터 조회 거부'
        with self.make_client(**CONNECTION) as anonymous:
            try:
                anonymous[DATABASES[0]][COLLECTION].find_one(self.document_id)
            except OperationFailure as error:
                if error.code != UNAUTHORIZED:
                    raise
                self.record(name, True)
            else:
                self.record(name, False)
                raise RuntimeError('AUTHORIZATION_NOT_ENFORCED')

    def authenticated(self, client):
        users = client.admin.command('connectionStatus')['authInfo']['authenticatedUsers']
        matched = any(user.get('user') == USER and user.get('db') == 'admin' for user in users)
        self.record('파이프라인 전용 계정 인증', matched)
        if not matched:
            raise RuntimeError('AUTHENTICATED_USER_MISMATCH')

    def documents(self, client, database):
        """검사 문서는 중간에 실패해도 지웁니다."""
        collection = client[database][COLLECTION]
        document = {**self.document_id, 'purpose': 'AWS 연결 검사', 'value': 1}
        try:
            inserted = collection.insert_one(document)
            self.record(f'{database}: 검사 문서 저장', inserted.acknowledged)
            self.record(f'{database}: 저장 내용 조회 일치', collection.find_one(self.document_id) == document)
            updated = collection.update_one(self.document_id, {'$set': {'value': 2}})
            loaded = collection.find_one(self.document_id)
            self.record(f'{database}: 검사 문서 수정',
                        updated.modified_count == 1 and loaded is not None and loaded.get('value') == 2)
        finally:
            deleted = collection.delete_one(self.document_id)
            self.record(f'{database}: 검사 문서 삭제', deleted.deleted_count == 1)

    def run(self, password):
        self.anonymous_refused()
        client = self.make_client(**CONNECTION, username=USER, password=password, authSource='admin')
        try:
            self.authenticated(client)
            for database in DATABASES:
                self.documents(client, database)
        finally:
            client.close()

    def failed(self, error):
        """오류 문장에는 접속 정보가 들어갈 수 있어 종류와 번호만 기록합니다."""
        self.report['error'] = {'type': type(error).__name__, 'code': getattr(error, 'code', None)}
        self.record('전체 연결 검사 완료', False)
        print('연결·인증·권한을 확인하세요. 비밀번호는 공유하지 마세요.')
        print(f"오류 유형: {self.report['error']['type']} / 코드: {self.report['error']['code']}")
        print('중간 실패 시 이번 run_id의 검사 문서가 남았는지 확인이 필요할 수 있습니다.')

    def save(self):
        checks = self.report['checks']
        self.report['passed'] = bool(checks) and all(check['passed'] for check in checks)
        RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
        path = RESULT_FOLDER / f'aws_mongo_check_{stamp()}.json'
        write_json(path, self.report, allow_nan=True)
        return path


def check_aws_mongodb(make_client):
    """검사를 실행하고 (통과 여부, 기록 경로)를 돌려줍니다."""
    from pymongo.errors import PyMongoError
    check = MongoCheck(make_client)
    password = getpass.getpass('ksl_pipeline 비밀번호 (화면에 표시되지 않음): ')
    try:
        check.run(password)
    except (PyMongoError, RuntimeError, OSError) as error:
        check.failed(error)
    path = check.save()
    return check.report['passed'], path
