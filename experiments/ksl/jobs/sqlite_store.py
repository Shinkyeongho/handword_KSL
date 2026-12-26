"""작업과 결과를 이 컴퓨터의 SQLite 파일에 저장합니다."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from .records import now

COLUMNS = ('sequence_id', 'client_request_id', 'fingerprint', 'status', 'created_at', 'updated_at',
           'result_json', 'error_code')
CREATE_TABLE = '''CREATE TABLE IF NOT EXISTS jobs (
                sequence_id TEXT PRIMARY KEY, client_request_id TEXT UNIQUE NOT NULL,
                fingerprint TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                result_json TEXT, error_code TEXT)'''


class SqliteJobStore:
    """LocalJobService가 쓰는 저장소입니다. MongoJobStore와 같은 메서드를 가집니다."""

    name = 'sqlite'
    busy_message = '대기열이 가득 찼습니다. 잠시 후 같은 요청으로 재시도하세요.'

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute(CREATE_TABLE)

    @contextmanager
    def connect(self):
        """작업마다 새로 연결하고, 오류가 나면 되돌린 뒤 닫습니다."""
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def check(self):
        """파일 저장소라 따로 확인할 연결이 없습니다."""

    def fail_unfinished(self, code):
        """실행 중이던 입력은 메모리에만 있어 다시 실행하지 않고 실패로 바꿉니다."""
        with self.connect() as connection:
            connection.execute("UPDATE jobs SET status='failed', error_code=?, updated_at=? "
                               "WHERE status IN ('queued','processing')", (code, now()))

    def _one(self, column, value):
        with self.connect() as connection:
            row = connection.execute(f'SELECT * FROM jobs WHERE {column}=?', (value,)).fetchone()
        return _to_row(row) if row else None

    def find(self, sequence_id):
        return self._one('sequence_id', sequence_id)

    def find_key(self, client_request_id):
        return self._one('client_request_id', client_request_id)

    def insert(self, row):
        values = (row['_id'], *(row[name] for name in COLUMNS[1:6]), None, None)
        with self.connect() as connection:
            connection.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)', values)

    def update(self, sequence_id, status, result=None, error=None):
        text = None if result is None else json.dumps(result, ensure_ascii=False, allow_nan=False)
        with self.connect() as connection:
            connection.execute(
                'UPDATE jobs SET status=?, updated_at=?, result_json=?, error_code=? WHERE sequence_id=?',
                (status, now(), text, error, sequence_id))

    def close(self):
        """작업마다 연결을 닫으므로 할 일이 없습니다."""


def _to_row(saved):
    """SQLite 행을 MongoDB 문서와 같은 이름으로 맞춥니다."""
    row = dict(saved)
    text = row.pop('result_json')
    return {'_id': row.pop('sequence_id'), **row, 'result': json.loads(text) if text else None}
