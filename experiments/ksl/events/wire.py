"""Kafka에서 읽은 행이 어떤 형식인지, 행마다 무엇을 확인하는지 정합니다.

직접 만든 이벤트, 모의 팀 API가 보낸 이벤트, 실제 팀 토픽의 이벤트가 서로 형식이 다릅니다.
검사 흐름은 이 클래스만 바꿔 넣어 같은 코드를 씁니다.
"""
from .attempt import FIELDS, VERSION, validate_attempt
from .team import KIND

ATTEMPT_COLUMNS = ('schema_version INT, run_id STRING, event_id STRING, target_word STRING, '
                   'predicted_word STRING, occurred_at STRING')
TEAM_COLUMNS = ('schema_version INT, event_id STRING, event_type STRING, source STRING, word STRING, '
                'predicted_word STRING, event_time STRING, user_id STRING, sent_at STRING, received_at STRING')
RECOGNITION = KIND[:2]


class AttemptWire:
    """직접 만든 학습 시도 이벤트입니다. 메시지 키는 event_id입니다."""

    columns = ATTEMPT_COLUMNS
    renamed = {}
    only_known_version = True

    def where(self, events):
        """이 검사가 읽을 행만 남깁니다."""
        return events

    def to_attempt(self, row):
        """행을 검사해 학습 시도 이벤트로 바꿉니다. 문제가 있으면 ValueError입니다."""
        attempt = validate_attempt({name: row[name] for name in FIELDS})
        self.check(row, attempt)
        return attempt

    def check(self, row, attempt):
        if row.message_key != attempt['event_id']:
            raise ValueError('Kafka 메시지 키가 event_id와 다릅니다.')


class TeamWire(AttemptWire):
    """모의 팀 API가 발행한 이벤트입니다. 요청을 보낸 사용자와 시각이 그대로인지 봅니다."""

    columns = TEAM_COLUMNS
    renamed = {'word': 'target_word', 'event_time': 'occurred_at'}

    def __init__(self, user_id, receipt, repeated):
        self.user_id = user_id
        self.receipt = receipt
        self.repeated = repeated

    def where(self, events):
        from pyspark.sql import functions as F
        kind, source = RECOGNITION
        return events.where((F.col('event_type') == kind) & (F.col('source') == source))

    def check(self, row, attempt):
        if row.message_key != row.user_id or row.user_id != self.user_id:
            raise ValueError('Kafka 메시지 키가 요청의 user_id와 다릅니다.')
        if row.sent_at != self.receipt['sent_at'] or not row.received_at:
            raise ValueError('Kafka 메시지의 sent_at 또는 received_at이 다릅니다.')
        # 같은 이벤트를 다시 보내면 받은 시각은 달라집니다.
        if not self.repeated and row.received_at != self.receipt['received_at']:
            raise ValueError('Kafka 메시지의 received_at이 다릅니다.')


class LiveTeamWire(AttemptWire):
    """팀이 실제로 발행한 이벤트입니다. 모르는 버전도 읽어서 이유와 함께 거부합니다."""

    columns = TEAM_COLUMNS
    renamed = TeamWire.renamed
    only_known_version = False

    def check(self, row, attempt):
        if (row.event_type, row.source) != RECOGNITION:
            raise ValueError('지정한 이벤트는 학습 모드 recognition_result가 아닙니다.')
        if not row.user_id or row.message_key != row.user_id:
            raise ValueError('Kafka 메시지 키가 본문의 user_id와 다릅니다.')
        for name in ('sent_at', 'received_at'):
            validate_attempt({**attempt, 'occurred_at': row[name]})


def select_events(records, wire, event_ids=None, run_id=None):
    """Kafka 행에서 검사할 이벤트만 골라 이름을 맞춥니다. event_ids가 없으면 run_id로 고릅니다."""
    from pyspark.sql import functions as F
    scope = F.col('event_id').isin(*event_ids) if event_ids else F.col('run_id') == run_id
    if wire.only_known_version:
        scope = scope & (F.col('schema_version') == VERSION)
    value = F.from_json(F.col('value').cast('string'), wire.columns).alias('event')
    key = F.col('key').cast('string').alias('message_key')
    events = records.select('partition', 'offset', key, value) \
        .select('partition', 'offset', 'message_key', 'event.*').where(scope)
    events = wire.where(events)
    for old, new in wire.renamed.items():
        events = events.withColumnRenamed(old, new)
    return events
