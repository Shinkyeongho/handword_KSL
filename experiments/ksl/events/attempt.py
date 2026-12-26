"""학습 시도 이벤트의 형식을 확인하고 시각 표기를 UTC 밀리초로 맞춥니다."""
from datetime import datetime, timedelta
import re

VERSION = 1
TARGET_WORDS = frozenset({'커피', '춥다', '감사', '우유', '자다'})
PREDICTIONS = TARGET_WORDS | {'기타', None}
UTC_TIMESTAMP = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|\+00:00)')
FIELDS = ('schema_version', 'event_id', 'target_word', 'predicted_word', 'occurred_at')


def utc_text(moment):
    """2026-11-20T01:00:10.000Z 모양으로 적습니다."""
    return moment.isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def validate_attempt(event):
    """형식이 맞으면 시각 표기만 맞춘 이벤트를 돌려주고, 아니면 ValueError입니다."""
    if type(event['schema_version']) is not int or event['schema_version'] != VERSION:
        raise ValueError('지원하는 schema_version은 정수 1입니다.')
    event_id = event['event_id']
    if not isinstance(event_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', event_id):
        raise ValueError('event_id는 1~128자의 영문·숫자·밑줄·하이픈이어야 합니다.')
    if event['target_word'] not in TARGET_WORDS or event['predicted_word'] not in PREDICTIONS:
        raise ValueError('지원하지 않는 단어입니다.')
    value = event['occurred_at']
    if not isinstance(value, str) or not UTC_TIMESTAMP.fullmatch(value):
        raise ValueError('occurred_at은 UTC 표기가 있는 ISO 8601 시각이어야 합니다.')
    moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if moment.utcoffset() != timedelta(0):
        raise ValueError('occurred_at은 UTC 기준이어야 합니다.')
    return {**event, 'occurred_at': utc_text(moment)}


def example(event_id, **changes):
    """검사에 쓰는 합성 이벤트입니다."""
    return {'schema_version': VERSION, 'event_id': event_id, 'target_word': '커피', 'predicted_word': '커피',
            'occurred_at': '2026-11-20T01:00:10Z', **changes}
