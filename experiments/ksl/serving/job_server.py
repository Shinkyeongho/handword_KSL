"""표준 라이브러리만으로 만든 작업 접수 HTTP 서버입니다. 이 컴퓨터(127.0.0.1)에서만 접속됩니다."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re

from ..jobs.errors import ApiError

MAX_BODY_BYTES = 1_000_000


def _refuse_constant(name):
    raise ValueError(name)


class JobServer(ThreadingHTTPServer):
    """service를 나중에 연결할 수 있어, 포트를 먼저 확보한 뒤 저장소를 열 수 있습니다."""

    # Windows에서는 이 값을 켜면 이미 쓰는 포트에 다른 서버가 또 연결됩니다.
    allow_reuse_address = os.name != 'nt'

    def __init__(self, port, service=None):
        self.service = service
        super().__init__(('127.0.0.1', port), JobHandler)


class JobHandler(BaseHTTPRequestHandler):
    """GET /health, GET /jobs/{id}, POST /jobs를 처리합니다."""

    def do_GET(self):
        self._handle(self._get)

    def do_POST(self):
        self._handle(self._post)

    def _handle(self, action):
        try:
            self._respond(*action())
        except ApiError as error:
            self._respond(error.status, {'error': {'code': error.code, 'message': error.message}})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self._respond(500, {'error': {'code': 'INTERNAL_ERROR', 'message': '서버 내부 오류입니다.'}})

    def _respond(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _get(self):
        service = self.server.service
        if self.path == '/health':
            service.check_storage()
            return 200, {'status': 'ready', 'storage': service.storage_name,
                         'model_sha256': service.predictor.model_hash, 'local_only': True}
        if self.path.startswith('/jobs/'):
            sequence_id = self.path[len('/jobs/'):]
            if not re.fullmatch(r'[a-f0-9-]{36}', sequence_id):
                raise ApiError(404, 'JOB_NOT_FOUND', '해당 작업이 없습니다.')
            return 200, service.get(sequence_id)
        raise ApiError(404, 'NOT_FOUND', '없는 API 경로입니다.')

    def _post(self):
        if self.path != '/jobs':
            raise ApiError(404, 'NOT_FOUND', '없는 API 경로입니다.')
        record, reused = self.server.service.submit(self._read_json())
        return 200 if reused else 202, {**record, 'reused': reused}

    def _read_json(self):
        if self.headers.get('Transfer-Encoding'):
            raise ApiError(400, 'UNSUPPORTED_ENCODING', 'Content-Length가 필요합니다.')
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            raise ApiError(400, 'INVALID_LENGTH', '길이 헤더가 올바르지 않습니다.')
        if not 0 < length <= MAX_BODY_BYTES:
            raise ApiError(413, 'BODY_SIZE', '요청은 1바이트~1MB 범위여야 합니다.')
        try:
            return json.loads(self.rfile.read(length), parse_constant=_refuse_constant)
        except (ValueError, UnicodeDecodeError):
            raise ApiError(422, 'INVALID_JSON', '표준 JSON 형식이 필요합니다.')


def serve_until_stopped(server, close_service):
    """Ctrl+C를 누를 때까지 요청을 받고, 끝나면 서버와 서비스를 닫습니다."""
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        close_service()
