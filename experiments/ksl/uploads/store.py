"""업로드한 영상을 검사한 뒤 파일과 목록(SQLite)에 저장합니다."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import uuid

from ..common.files import sha256_file
from ..common.folders import VIDEO_UPLOAD
from ..jobs.errors import ApiError

MIB = 1024 * 1024
HEADER_BYTES = 12
PROBE_SCRIPT = VIDEO_UPLOAD / 'probe_uploaded_video.py'
PROBE_SECONDS = 20
CREATE_TABLE = 'CREATE TABLE IF NOT EXISTS videos (file_id TEXT PRIMARY KEY, record_json TEXT NOT NULL)'


@dataclass(frozen=True)
class UploadLimits:
    """업로드한 영상 하나의 제한입니다."""
    max_file_bytes: int = 50 * MIB
    max_seconds: float = 10
    max_side: int = 1920
    max_frames: int = 1000

    @property
    def max_request_bytes(self):
        """파일 앞뒤에 붙는 multipart 구분자까지 포함한 요청 크기입니다."""
        return self.max_file_bytes + 64 * 1024


def probe_in_child(path, limits):
    """별도 프로세스에서 영상을 검사하고 영상 정보를 돌려줍니다."""
    command = [sys.executable, str(PROBE_SCRIPT), '--path', str(path), '--max-seconds', str(limits.max_seconds),
               '--max-side', str(limits.max_side), '--max-frames', str(limits.max_frames)]
    try:
        child = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                               timeout=PROBE_SECONDS)
    except subprocess.TimeoutExpired:
        raise ApiError(422, 'VIDEO_PROBE_TIMEOUT', '영상 검사 시간이 초과되었습니다.')
    try:
        answer = json.loads(child.stdout)
    except ValueError:
        raise ApiError(500, 'VIDEO_PROBE_FAILED', '영상 검사 프로그램이 실패했습니다. 서버 환경을 확인하세요.')
    if not answer.get('ok'):
        raise ApiError(422, answer.get('code', 'INVALID_VIDEO'), answer.get('message', '영상 검사 실패'))
    if child.returncode:
        raise ApiError(500, 'VIDEO_PROBE_FAILED', '영상 검사 프로그램이 비정상 종료됐습니다.')
    return answer['video_info']


class VideoStore:
    """영상 파일은 files 폴더에, 정보는 registry.sqlite3에 저장합니다. 검사 방법은 probe로 바꿉니다."""

    def __init__(self, root, limits=UploadLimits(), probe=probe_in_child):
        self.root = Path(root).resolve()
        self.files = self.root / 'files'
        self.scratch = self.root / 'tmp'
        self.files.mkdir(parents=True, exist_ok=True)
        self.scratch.mkdir(exist_ok=True)
        self.registry = self.root / 'registry.sqlite3'
        self.limits = limits
        self.probe = probe
        self.slots = threading.BoundedSemaphore(2)
        with self._connect() as connection:
            connection.execute(CREATE_TABLE)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.registry, timeout=10)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _path(self, file_id):
        return self.files / f'{file_id}.mp4'

    def get(self, file_id):
        """(저장 정보, 파일 경로)입니다. 저장한 뒤 파일이 바뀌었으면 오류입니다."""
        missing = ApiError(404, 'VIDEO_NOT_FOUND', '해당 파일 ID가 없습니다.')
        if not re.fullmatch(r'[a-f0-9-]{36}', file_id):
            raise missing
        with self._connect() as connection:
            row = connection.execute('SELECT record_json FROM videos WHERE file_id=?', (file_id,)).fetchone()
        if row is None:
            raise missing
        record, path = json.loads(row[0]), self._path(file_id)
        if not path.is_file() or path.stat().st_size != record['bytes'] or sha256_file(path) != record['sha256']:
            raise ApiError(409, 'STORED_FILE_CHANGED', '저장된 파일이 없거나 변경되었습니다.')
        return record, path

    def store(self, stream, filename):
        """검사를 통과한 영상만 새 파일 ID로 저장하고 저장 정보를 돌려줍니다."""
        if not filename or Path(filename.replace('\\', '/')).suffix.lower() != '.mp4':
            raise ApiError(415, 'UNSUPPORTED_FILE_EXTENSION', '이번 시제품은 MP4 확장자 파일만 받습니다.')
        if not self.slots.acquire(blocking=False):
            raise ApiError(429, 'UPLOAD_BUSY', '파일 검사 중입니다. 잠시 후 재시도하세요.')
        file_id = str(uuid.uuid4())
        temporary, target = self.scratch / f'{file_id}.tmp.mp4', self._path(file_id)
        registered = False
        try:
            size, digest = self._receive(stream, temporary)
            _check_header(temporary)
            record = {'schema_version': 'video-upload-experiment-v1', 'file_id': file_id, 'status': 'stored',
                      'sha256': digest, 'bytes': size, 'video_info': self.probe(temporary, self.limits),
                      'created_at': datetime.now(timezone.utc).isoformat()}
            temporary.rename(target)
            self._register(record)
            registered = True
            return record
        finally:
            # 이번 요청에서 만든 임시 파일과 목록에 없는 파일만 지웁니다.
            temporary.unlink(missing_ok=True)
            if not registered:
                target.unlink(missing_ok=True)
            self.slots.release()

    def _receive(self, stream, temporary):
        """조금씩 받아 쓰면서 용량을 확인하고 (크기, 해시)를 돌려줍니다."""
        size, digest = 0, hashlib.sha256()
        with temporary.open('xb') as output:
            while block := stream.read(MIB):
                size += len(block)
                if size > self.limits.max_file_bytes:
                    raise ApiError(413, 'FILE_TOO_LARGE', '영상 파일의 용량 제한을 초과했습니다.')
                output.write(block)
                digest.update(block)
        if not size:
            raise ApiError(422, 'EMPTY_VIDEO', '빈 파일은 받을 수 없습니다.')
        return size, digest.hexdigest()

    def _register(self, record):
        text = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self._connect() as connection:
            connection.execute('INSERT INTO videos VALUES (?,?)', (record['file_id'], text))


def _check_header(path):
    """확장자만 mp4인 파일을 디코더에 넘기기 전에 거릅니다."""
    with path.open('rb') as stream:
        header = stream.read(HEADER_BYTES)
    if len(header) < HEADER_BYTES or header[4:8] != b'ftyp':
        raise ApiError(422, 'INVALID_VIDEO', 'MP4 파일 헤더를 확인할 수 없습니다.')
