"""원하는 때에 멈추고 실패하는 예측기로, 작업 서비스의 대기열·실패·재시작을 확인합니다."""
from pathlib import Path
import tempfile
import threading
import time

from ..jobs.errors import ApiError
from ..jobs.local_service import LocalJobService
from ..jobs.records import FINISHED, now
from ..jobs.requests import FeatureRequestReader
from ..jobs.sqlite_store import SqliteJobStore
from .progress import expect

ANY_INPUT = FeatureRequestReader(validate=lambda value: None)


class ControlledPredictor:
    """release를 켤 때까지 추론을 끝내지 않습니다."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def predict(self, value):
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError('검사 대기 시간 초과')
        if value.get('fail'):
            raise RuntimeError('검사용 실패')
        return {'candidate': 'test'}


def expect_status(status, action):
    """action이 지정한 HTTP 번호의 오류로 거부되는지 봅니다."""
    try:
        action()
    except ApiError as error:
        expect(error.status == status, f'{status} 대신 {error.status} 오류입니다.')
    else:
        raise AssertionError('예상한 오류가 발생하지 않았습니다.')


def wait_finished(service, sequence_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        row = service.get(sequence_id)
        if row['status'] in FINISHED:
            return row
        time.sleep(.01)
    raise AssertionError('작업 종료 시간 초과')


def _payload(key, **value):
    return {'client_request_id': key, 'input': value}


class ServiceCheck:
    """대기열 한 칸짜리 서비스를 만들어 검사합니다. names는 결과에 적을 이름입니다."""

    def __init__(self, store, names):
        self.names = names
        self.engine = ControlledPredictor()
        self.service = LocalJobService(store, self.engine, ANY_INPUT, capacity=1)
        self.accepted = None
        self.checks = []

    def _passed(self, name):
        self.checks.append(self.names[name])

    def accept_while_busy(self):
        self.accepted, _ = self.service.submit(_payload('one'))
        expect(self.engine.entered.wait(2), '추론이 시작되지 않았습니다.')
        expect(self.service.get(self.accepted['sequence_id'])['status'] == 'processing', '처리 중 상태가 아닙니다.')
        self._passed('accept')
        expect_status(503, lambda: self.service.submit(_payload('two')))
        self._passed('full')

    def repeat(self):
        replay, reused = self.service.submit(_payload('one'))
        expect(reused and replay['sequence_id'] == self.accepted['sequence_id'], '같은 요청이 새 작업이 됐습니다.')
        self._passed('repeat')

    def finish_and_fail(self):
        self.engine.release.set()
        first = wait_finished(self.service, self.accepted['sequence_id'])
        expect(first['status'] == 'completed', '작업이 완료되지 않았습니다.')
        failed, _ = self.service.submit(_payload('fail', fail=True))
        second = wait_finished(self.service, failed['sequence_id'])
        expect(second['error']['code'] == 'INFERENCE_FAILED', '실패 코드가 다릅니다.')
        self._passed('fail')

    def close(self):
        self.engine.release.set()
        self.service.close()


SQLITE_NAMES = {'accept': '추론이 막혀 있어도 접수 반환·상태 조회 가능', 'full': '대기열 포화 503',
                'repeat': '처리 중 동일 요청 중복 방지', 'fail': '추론 예외를 failed 상태로 저장'}


def interrupted(service):
    """추론 도중 꺼진 작업이 다시 켠 뒤 실패로 바뀌었는지 봅니다."""
    expect(service.get('interrupted')['error']['code'] == 'SERVER_RESTARTED', '중단된 작업이 실패로 바뀌지 않았습니다.')


def check_sqlite_service():
    """임시 폴더에서 검사하고 통과한 항목을 돌려줍니다."""
    with tempfile.TemporaryDirectory() as folder:
        store = SqliteJobStore(Path(folder) / 'jobs.sqlite3')
        check = ServiceCheck(store, SQLITE_NAMES)
        try:
            check.accept_while_busy()
            check.repeat()
            check.finish_and_fail()
        finally:
            check.close()
        with store.connect() as connection:
            connection.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)',
                               ('interrupted', 'interrupted', 'hash', 'processing', now(), now(), None, None))
        return check.checks + _restarted(store, check)


def _restarted(store, before):
    service = LocalJobService(store, before.engine, ANY_INPUT)
    try:
        sequence_id = before.accepted['sequence_id']
        expect(service.get(sequence_id)['status'] == 'completed', '완료한 작업이 사라졌습니다.')
        interrupted(service)
        same, reused = service.submit(_payload('one'))
        expect(reused and same['sequence_id'] == sequence_id, '다시 켠 뒤 같은 요청이 새 작업이 됐습니다.')
        return ['재시작 후 완료 결과·중복 방지 유지', '중단 작업은 SERVER_RESTARTED 실패로 전환']
    finally:
        service.close()
