"""작업 API의 응답과 MongoDB에 저장된 문서가 같은지 확인합니다."""
from contextlib import contextmanager
from datetime import datetime, timezone
import threading
import uuid

from ..common.files import read_json
from ..common.folders import latest
from ..common.mongo import LOCAL_URI, connect
from ..jobs.local_service import LocalJobService
from ..jobs.mongo_store import COLLECTION, KEY_INDEX, MongoJobStore
from ..jobs.records import now
from ..serving.job_server import JobServer
from .job_api import JobApi, check_job_api, print_report
from .job_service import ANY_INPUT, ServiceCheck, interrupted
from .progress import expect, finish

MONGO_NAMES = {'accept': '추론 완료 전 접수·상태 조회', 'full': '대기열 제한', 'fail': '실패 상태 저장'}
FAILURES = 'failure_checks'


def latest_report(results, message=None):
    """가장 최근의 작업 API 검사 기록입니다."""
    return latest(results.glob('*/job_api_check.json'), message)


def check_mongo_job(port, database, results, engine=None, request_path=None):
    """engine이 있으면 새로 검사하고, 없으면 마지막 검사의 작업을 다시 조회합니다."""
    api = JobApi(port)
    status, health = api.health()
    expect(status == 200 and health['storage'] == 'mongodb', 'MongoDB API에 연결했는지 확인하세요.')
    if engine:
        print_report(*check_job_api(port, engine, request_path, results))
    path = latest_report(results, '먼저 일반 검사를 실행하세요.')
    saved = read_json(path)['completed']
    status, current = api.get(saved['sequence_id'])
    expect(status == 200 and current['status'] == 'completed')
    _same_document(database, current, saved)
    print('[PASS] MongoDB 문서와 API 결과 일치')
    print('[PASS] 요청 키 유일 인덱스·문서 1개 확인')
    record = {'database': database, 'collection': COLLECTION, 'sequence_id': current['sequence_id'],
              'status': current['status'], 'candidate': current['result']['candidate'],
              'mongodb_matches_api': True, 'unique_index_checked': True,
              'mode': '새 HTTP 검사 후 저장 검증' if engine else '기존 작업 재조회',
              'checked_at': datetime.now(timezone.utc).isoformat()}
    return finish(path.parent, 'mongo_check.json' if engine else 'mongo_recheck.json', record)


def _same_document(database, current, saved):
    with connect() as client:
        jobs = client[database][COLLECTION]
        row = jobs.find_one({'_id': current['sequence_id']})
        expect(row is not None and row['status'] == 'completed')
        expect(row['result'] == current['result'] == saved['result'])
        expect(jobs.count_documents({'client_request_id': row['client_request_id']}) == 1)
        expect(jobs.index_information()[KEY_INDEX]['unique'] is True)


@contextmanager
def running_server(engine, database):
    """빈 포트에서 서버를 켜고 포트 번호를 넘깁니다. 끝나면 서버와 DB 연결을 닫습니다."""
    service = LocalJobService(MongoJobStore(connect(LOCAL_URI), database), engine)
    server = JobServer(0, service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        thread.join()


def check_integration(engine, request_path, results):
    """검사 전용 DB를 새로 만들어 저장, 다시 켜기, 실패, 중단을 차례로 확인합니다."""
    database = f'ksl_demo_agent_{uuid.uuid4().hex[:12]}'
    with running_server(engine, database) as port:
        print('MongoDB 검증 기록:', check_mongo_job(port, database, results, engine, request_path))
    # 서버와 연결을 새로 만들어, 메모리가 아니라 디스크에 저장된 결과를 읽습니다.
    with running_server(engine, database) as port:
        print('MongoDB 검증 기록:', check_mongo_job(port, database, results))
    checks = _failures(database)
    finish(results, 'integration_agent.json', {
        'database': database, 'actual_mongodb': True, 'checks': checks,
        'scope': '별도 에이전트 실습 DB에서 검사. 사용자 기본 실습 DB와 기존 데이터는 변경하지 않음.'})
    return checks


def _failures(database):
    store = MongoJobStore(connect(LOCAL_URI), database, FAILURES)
    check = ServiceCheck(store, MONGO_NAMES)
    try:
        check.accept_while_busy()
        check.checks.append(_refuse_duplicate(store))
        check.finish_and_fail()
        store.collection.insert_one({'_id': 'interrupted', 'client_request_id': 'interrupted',
                                     'status': 'processing', 'created_at': now(), 'updated_at': now()})
    finally:
        check.close()
    service = LocalJobService(MongoJobStore(connect(LOCAL_URI), database, FAILURES), check.engine, ANY_INPUT)
    try:
        interrupted(service)
    finally:
        service.close()
    return check.checks + ['중단 작업 재시작 실패 처리']


def _refuse_duplicate(store):
    """서비스의 확인을 거치지 않고 직접 넣어도 DB가 같은 요청 키를 거부하는지 봅니다."""
    from pymongo.errors import DuplicateKeyError
    try:
        store.collection.insert_one({'_id': 'unique-check', 'client_request_id': 'one'})
    except DuplicateKeyError:
        return '실제 MongoDB 유일 인덱스 중복 거부'
    raise AssertionError('중복 입력을 허용했습니다.')
