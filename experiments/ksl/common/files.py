"""파일을 읽고 쓰고, 내용이 같은지 해시로 확인합니다."""
import csv
import hashlib
import json

HASH_BLOCK_BYTES = 1024 * 1024


def sha256_file(path):
    """파일을 조금씩 읽어 SHA-256을 구합니다."""
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(HASH_BLOCK_BYTES), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path, encoding='utf-8'):
    return json.loads(path.read_text(encoding=encoding))


def to_json(value, allow_nan=True):
    """사람이 읽는 형식의 JSON 문자열을 만듭니다."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=allow_nan)


def write_json(path, value, allow_nan=False):
    """JSON 파일을 저장합니다. NaN·무한대는 기본으로 거부합니다."""
    path.write_text(to_json(value, allow_nan), encoding='utf-8')


def create_json(path, value, message=None):
    """새 파일로만 저장하고, message가 있으면 다시 읽어 같은 내용인지 확인합니다."""
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    if message and read_json(path) != value:
        raise RuntimeError(message)


def read_rows(path):
    """머리글이 있는 CSV를 딕셔너리 목록으로 읽습니다."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, fields=None):
    """딕셔너리 목록을 엑셀에서도 열리는 CSV로 저장합니다."""
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(value, allow_nan=False):
    """키 순서에 영향을 받지 않는 내용 해시를 만듭니다."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=allow_nan)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
