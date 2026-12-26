"""이벤트를 한 번씩만 기록하는 원장과, 원장으로 계산한 통계를 MongoDB에 저장합니다."""
from datetime import datetime, timezone
import hashlib
import json

MAX_DOCUMENTS = 10000
COUNT_FIELDS = {'class_id': 1, 'display_name': 1, 'status': 1, 'event_time': 1}
TIME_BASIS = 'kafka_publish_time'


def event_fingerprint(event):
    """이전에 저장한 원장과 비교할 수 있도록 처음 정한 방식 그대로 해시를 만듭니다."""
    return hashlib.sha256(json.dumps(event, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def ledger_document(row, event, status):
    """Kafka 행 하나를 원장 문서로 만듭니다. 시각은 이벤트를 발행한 시각입니다."""
    candidate = event.get('candidate') or {'class_id': '', 'display_name': ''}
    return {'_id': event['event_id'], 'sequence_id': event['sequence_id'], 'fingerprint': event_fingerprint(event),
            'event': event, 'status': status, 'class_id': candidate['class_id'],
            'display_name': candidate['display_name'],
            'event_time': datetime.fromtimestamp(row.event_epoch, timezone.utc),
            'source': {'topic': row.topic, 'partition': row.partition, 'offset': row.offset}}


class StatsLedger:
    """같은 이벤트가 여러 번 와도 원장에는 한 번만 남습니다."""

    def __init__(self, database, rules):
        self.database = database
        self.rules = rules
        self.events = database['event_ledger']
        self.events.create_index('sequence_id', unique=True)

    def add(self, row, batch_id):
        """이벤트를 원장에 넣습니다. 형식이 틀리면 거부 목록에 이유를 남깁니다."""
        try:
            event, status = self.rules.read(row.topic, row.value)
        except (ValueError, TypeError) as error:
            self.database['rejected_events'].update_one(
                {'_id': f'{row.topic}:{row.partition}:{row.offset}'},
                {'$setOnInsert': {'reason': str(error), 'batch_id': batch_id}}, upsert=True)
            return
        self._insert(ledger_document(row, event, status))

    def _insert(self, document):
        from pymongo.errors import DuplicateKeyError
        try:
            self.events.update_one({'_id': document['_id']}, {'$setOnInsert': document}, upsert=True)
        except DuplicateKeyError:
            raise RuntimeError('같은 작업에 다른 최종 이벤트가 있습니다. 원장을 확인하세요.')
        saved = self.events.find_one({'_id': document['_id']})
        if saved['fingerprint'] != document['fingerprint']:
            raise RuntimeError('같은 이벤트 ID의 내용이 변경됐습니다.')

    def documents(self):
        """통계를 계산할 원장 전체입니다. 시연용이라 10,000건까지만 받습니다."""
        found = list(self.events.find({}, COUNT_FIELDS).limit(MAX_DOCUMENTS + 1))
        if len(found) > MAX_DOCUMENTS:
            raise RuntimeError('소규모 시제품 원장 10,000건 한도입니다. 데이터 삭제 대신 집계 설계를 확장하세요.')
        return found

    def save_counts(self, tables, batch_id):
        """{컬렉션 이름: 문서 목록}을 통째로 바꿔 씁니다. 더하지 않으므로 다시 실행해도 값이 같습니다."""
        from pymongo import ReplaceOne
        for name, documents in tables.items():
            if documents:
                self.database[name].bulk_write([
                    ReplaceOne({'_id': document['_id']},
                               {**document, 'batch_id': batch_id, 'time_basis': TIME_BASIS}, upsert=True)
                    for document in documents])

    def save_progress(self, rows, batch_id, count):
        """어디까지 읽었는지 토픽과 파티션별로 남깁니다."""
        offsets = {}
        for row in rows:
            key = f'{row.topic}:{row.partition}'
            offsets[key] = max(row.offset, offsets.get(key, -1))
        for key, offset in offsets.items():
            self.database['source_offsets'].update_one({'_id': key}, {'$max': {'offset': offset}}, upsert=True)
        self.database['stream_progress'].update_one(
            {'_id': 'stats-v1'},
            {'$set': {'batch_id': batch_id, 'ledger_count': count, 'last_batch_offsets': offsets}}, upsert=True)
