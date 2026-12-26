"""요청·완료·실패 이벤트의 형식과 토픽을 정합니다."""
import json

from ..common.names import topics

SCHEMA = 'sign-recognition-event-v1'
RETENTION_MS = '86400000'


def init_topics(broker, prefix):
    """토픽 3개를 만듭니다. 이미 있으면 그대로 둡니다."""
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError
    admin = KafkaAdminClient(bootstrap_servers=broker, request_timeout_ms=10000)
    try:
        for topic in topics(prefix).values():
            try:
                admin.create_topics([NewTopic(topic, 1, 1, topic_configs={'retention.ms': RETENTION_MS})])
            except TopicAlreadyExistsError:
                pass
    finally:
        admin.close()


def request_event(row):
    return _event(row, 'request', 'requested')


def result_event(row):
    """완료하면 단어 후보를, 실패하면 오류 코드를 함께 담습니다."""
    kind = 'completed' if row['status'] == 'completed' else 'failed'
    return {**_event(row, 'result', kind), 'status': row['status'],
            'candidate': (row.get('result') or {}).get('candidate'), 'error_code': row.get('error_code')}


def _event(row, outbox, kind):
    return {'schema_version': SCHEMA, 'event_id': row['outbox'][outbox]['event_id'], 'event_type': kind,
            'sequence_id': row['_id'], 'model_sha256': row['model_sha256']}


def read_request(value):
    """요청 토픽에서 읽은 바이트를 이벤트로 바꿉니다. 형식이 다르면 ValueError입니다."""
    event = json.loads(value)
    if not isinstance(event, dict) or event.get('schema_version') != SCHEMA or event.get('event_type') != 'requested':
        raise ValueError('이벤트 형식 불일치')
    return event
