"""팀에서 정한 recognition_result 묶음 형식을 확인하고, 학습 시도 이벤트로 바꿉니다."""
from uuid import UUID

from .attempt import validate_attempt

BATCH_FIELDS = {'sent_at', 'count', 'events'}
KIND = ('recognition_result', 'practice', 'correct')
ID_FIELDS = ('event_id', 'user_id', 'session_id')
TEXT_FIELDS = ('lesson_id', 'app_version', 'model_version', 'device')
MAX_TEXT = 256


def to_attempt(event):
    """팀 형식의 이름(word, event_time)을 학습 시도 이벤트의 이름으로 바꿉니다."""
    return validate_attempt({
        'schema_version': event['schema_version'], 'event_id': event['event_id'], 'target_word': event['word'],
        'predicted_word': event.get('predicted_word'), 'occurred_at': event['event_time']})


def validate_team_batch(batch):
    """이벤트가 하나 든 묶음을 검사해 그 이벤트를 돌려줍니다. 형식이 다르면 ValueError입니다."""
    if not isinstance(batch, dict) or set(batch) != BATCH_FIELDS:
        raise ValueError('expected sent_at, count, events')
    events = batch['events']
    if type(batch['count']) is not int or batch['count'] != 1 or not isinstance(events, list) or len(events) != 1:
        raise ValueError('expected a batch with one test event')
    event = events[0]
    if not isinstance(event, dict) or (event.get('event_type'), event.get('source'), event.get('outcome')) != KIND:
        raise ValueError('expected a correct practice recognition result')
    event = {**event, **{name: str(UUID(event[name])) for name in ID_FIELDS}}
    for name in TEXT_FIELDS:
        if not isinstance(event[name], str) or not event[name].strip() or len(event[name]) > MAX_TEXT:
            raise ValueError(f'invalid {name}')
    if type(event['seq']) is not int or event['seq'] < 0 or type(event['attempt']) is not int or event['attempt'] < 1:
        raise ValueError('invalid seq or attempt')
    validate_attempt({**to_attempt(event), 'occurred_at': batch['sent_at']})
    return event
