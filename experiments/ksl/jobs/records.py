"""작업 하나의 저장 형식과 앱에 돌려주는 형식입니다."""
from datetime import datetime, timezone
import uuid

SCHEMA = 'sign-job-v1'
ACTIVE = ('queued', 'processing')
FINISHED = ('completed', 'failed')


def now():
    return datetime.now(timezone.utc).isoformat()


def new_row(request):
    """접수한 요청을 대기 상태의 작업으로 만듭니다."""
    stamp = now()
    return {'_id': str(uuid.uuid4()), 'client_request_id': request.key, 'fingerprint': request.fingerprint,
            'status': 'queued', 'created_at': stamp, 'updated_at': stamp, 'result': None, 'error_code': None}


def public(row):
    """앱에 보여 줄 항목만 고릅니다."""
    code = row.get('error_code')
    return {'schema_version': SCHEMA, 'sequence_id': row['_id'], 'client_request_id': row['client_request_id'],
            'status': row['status'], 'created_at': row['created_at'], 'updated_at': row['updated_at'],
            'result': row.get('result'), 'error': {'code': code} if code else None}
