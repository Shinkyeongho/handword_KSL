"""검사하는 동안만 켜는 모의 API입니다. 요청을 받아 검사하고 Kafka에 발행한 뒤 응답합니다."""
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
from typing import Callable
from urllib.request import Request, urlopen
from uuid import uuid4

from .attempt import VERSION, utc_text, validate_attempt
from .team import validate_team_batch

MAX_BODY_BYTES = 4096
ATTEMPT_FIELDS = {'target_word', 'predicted_word', 'occurred_at'}


def _read_attempt(payload):
    if not isinstance(payload, dict) or set(payload) != ATTEMPT_FIELDS:
        raise ValueError('expected target_word, predicted_word, occurred_at')
    return validate_attempt({**payload, 'schema_version': VERSION, 'event_id': f'api-probe-{uuid4().hex}'})


def _read_team(payload):
    """보낸 시각과 받은 시각을 더합니다. 값이 없는 항목은 이벤트에서 뺍니다."""
    event = {name: value for name, value in validate_team_batch(payload).items() if value is not None}
    return {**event, 'sent_at': payload['sent_at'], 'received_at': utc_text(datetime.now(timezone.utc))}


@dataclass(frozen=True)
class Endpoint:
    """모의 API 주소 하나의 규칙입니다. answer가 없으면 발행한 위치를 그대로 응답합니다."""
    path: str
    accepted: int
    refused: int
    read: Callable
    receipt_fields: tuple = ()
    answer: dict = None


ATTEMPT_ENDPOINT = Endpoint('/learning-attempts', 201, 400, _read_attempt)
TEAM_ENDPOINT = Endpoint('/v1/events', 202, 422, _read_team, ('sent_at', 'received_at'),
                         {'accepted': True, 'count': 1})


class ProbeServer(HTTPServer):
    """빈 포트에서 열리며, 마지막으로 발행한 위치를 receipt에 남깁니다."""

    def __init__(self, endpoint, publish):
        self.endpoint = endpoint
        self.publish = publish
        self.receipt = None
        super().__init__(('127.0.0.1', 0), ProbeHandler)


class ProbeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        self._respond(*self._handle(self.server.endpoint))

    def _handle(self, endpoint):
        if self.path != endpoint.path:
            return 404, {'error': 'unknown endpoint'}
        try:
            event = endpoint.read(self._read_json())
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            return endpoint.refused, {'error': str(error)}
        try:
            saved = self.server.publish(event)
        except Exception as error:
            return 503, {'error': f'Kafka publish failed: {type(error).__name__}'}
        self.server.receipt = {'event_id': event['event_id'], 'partition': saved.partition, 'offset': saved.offset,
                               **{name: event[name] for name in endpoint.receipt_fields}}
        return endpoint.accepted, endpoint.answer or self.server.receipt

    def _read_json(self):
        size = int(self.headers.get('Content-Length', '0'))
        if not 0 < size <= MAX_BODY_BYTES:
            raise ValueError('JSON must be 1–4096 bytes')
        return json.loads(self.rfile.read(size))

    def _respond(self, status, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        """검사 결과만 보이도록 요청 기록은 출력하지 않습니다."""


def post_to_probe(body, publish, endpoint):
    """모의 API를 켜고 요청 하나를 보낸 뒤 발행 위치를 돌려줍니다. 거부되면 HTTPError입니다."""
    with ProbeServer(endpoint, publish) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            request = Request(f'http://127.0.0.1:{server.server_port}{endpoint.path}', data=body,
                              headers={'Content-Type': 'application/json'}, method='POST')
            with urlopen(request, timeout=20) as response:
                if response.status != endpoint.accepted:
                    raise RuntimeError(f'expected HTTP {endpoint.accepted}, got {response.status}')
                payload = json.load(response)
            if server.receipt is None or payload != (endpoint.answer or server.receipt):
                raise RuntimeError('unexpected HTTP response or missing Kafka acknowledgement')
            return server.receipt
        finally:
            server.shutdown()
            worker.join()
