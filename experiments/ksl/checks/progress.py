"""통합 검사에서 통과한 항목을 출력하고 모으며, 결과가 나올 때까지 기다립니다."""
import json
import time
import uuid

from ..common.files import write_json


def expect(condition, detail=''):
    """검사 조건이 거짓이면 AssertionError로 멈춥니다. python -O에서도 빠지지 않습니다."""
    if not condition:
        raise AssertionError(detail)


def require(condition, message):
    """실행 순서나 설정이 맞지 않으면 이유를 알리고 멈춥니다."""
    if not condition:
        raise RuntimeError(message)


def until(check, seconds=180, interval=.5, message='확인 시간 초과'):
    """check가 참인 값을 돌려줄 때까지 되풀이하고 그 값을 돌려줍니다."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(interval)
    raise RuntimeError(message)


class Checks:
    """통과한 검사의 이름을 순서대로 모읍니다."""

    def __init__(self):
        self.names = []

    def __len__(self):
        return len(self.names)

    def passed(self, name):
        self.names.append(name)
        print('[PASS]', name, flush=True)


def client_key(purpose):
    """검사마다 겹치지 않는 요청 키를 만듭니다."""
    return f'{purpose}-{uuid.uuid4().hex}'


def copied(value):
    """값을 바꿔 잘못된 요청을 만들 수 있게 JSON 그대로 복사합니다."""
    return json.loads(json.dumps(value))


def finish(folder, name, record):
    """검사 기록을 저장하고 경로를 돌려줍니다."""
    path = folder / name
    write_json(path, record, allow_nan=True)
    return path
