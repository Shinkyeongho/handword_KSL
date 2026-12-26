"""실행 중인 로컬 서버에 요청을 보내고 (상태 번호, 응답)을 받습니다."""
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def send(url, data=None, headers=None, timeout=15):
    """(상태 번호, 응답 바이트)를 돌려줍니다. 4xx·5xx도 오류로 멈추지 않고 그대로 돌려줍니다."""
    try:
        with urlopen(Request(url, data=data, headers=headers or {}), timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def send_json(url, payload=None, content_type='application/json', timeout=15):
    """payload가 있으면 POST, 없으면 GET으로 보내고 JSON 응답을 읽습니다."""
    body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
    status, raw = send(url, body, {'Content-Type': content_type}, timeout)
    return status, json.loads(raw)
