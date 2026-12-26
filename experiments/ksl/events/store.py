"""학습 시도의 원장, 통계, 읽은 위치를 MongoDB에 저장하고 맞는지 확인합니다."""
from datetime import datetime, timedelta, timezone

from .spark import WINDOW_MINUTES

# 기본 검사에서 이벤트가 1·2·3건일 때 있어야 하는 (분, 시작, 끝)별 건수입니다.
EXPECTED_WINDOWS = {
    1: {(1, '01:00', '01:01'): 1, (5, '01:00', '01:05'): 1},
    2: {(1, '01:00', '01:01'): 1, (1, '01:01', '01:02'): 1, (5, '01:00', '01:05'): 2},
    3: {(1, '01:00', '01:01'): 1, (1, '01:01', '01:02'): 1, (1, '01:05', '01:06'): 1,
        (5, '01:00', '01:05'): 2, (5, '01:05', '01:10'): 1},
}


class AttemptStore:
    """검사 한 번(run_id)의 기록만 다룹니다. prefix는 운영 통계 DB에서 검사용 컬렉션을 구분합니다."""

    def __init__(self, database, run_id, prefix=''):
        self.run_id = run_id
        self.run = {'run_id': run_id}
        self.ledger = database[prefix + 'attempt_events']
        self.totals = database[prefix + 'word_totals']
        self.windows = database[prefix + 'word_windows']
        self.offsets = database[prefix + 'test_offsets']
        self.ledger.create_index('run_id')
        self.windows.create_index([('run_id', 1), ('window_minutes', 1)])

    def add(self, attempt):
        """같은 이벤트 ID는 한 번만 저장하고, 내용이 다르면 오류로 알립니다."""
        document = self._document(attempt)
        key = {'_id': document['_id']}
        self.ledger.update_one(key, {'$setOnInsert': document}, upsert=True)
        if self.ledger.find_one(key) != document:
            raise ValueError('같은 이벤트 ID로 다른 내용이 도착했습니다.')

    def _document(self, attempt):
        values = dict(attempt)
        return {'_id': values.pop('event_id'), 'run_id': self.run_id, **values}

    def samples(self):
        """통계를 셀 (단어, 시각) 목록입니다."""
        return [(row['target_word'], row['occurred_at'])
                for row in self.ledger.find(self.run, {'target_word': 1, 'occurred_at': 1})]

    def save_counts(self, rows):
        for row in rows:
            key = f'{self.run_id}:{row.target_word}'
            document = {'run_id': self.run_id, 'target_word': row.target_word, 'count': row['count']}
            table = self.totals
            if row.window_minutes:
                key, table = f'{key}:{row.window_minutes}:{row.start_epoch}', self.windows
                start, end = (datetime.fromtimestamp(value, timezone.utc) for value in (row.start_epoch, row.end_epoch))
                document.update(window_minutes=row.window_minutes, window_start=start, window_end=end)
            table.replace_one({'_id': key}, {'_id': key, **document}, upsert=True)

    def save_offsets(self, offsets):
        """원장과 통계를 모두 쓴 뒤에만 읽은 위치를 남깁니다."""
        for partition, offset in offsets.items():
            self.offsets.update_one({'_id': self._place(partition)}, {'$max': {'offset': offset}}, upsert=True)

    def _place(self, partition):
        return f'{self.run_id}:{partition}'

    def contains(self, event_id):
        return self.ledger.find_one({'_id': event_id}, {'_id': 1}) is not None

    def reached(self, partition, offset):
        """그 위치까지, 또는 그보다 뒤까지 저장했으면 참입니다."""
        return self.offsets.find_one({'_id': self._place(partition), 'offset': {'$gte': offset}}) is not None

    def stopped_at(self, partition, offset):
        """마지막으로 저장한 위치가 정확히 그곳이면 참입니다."""
        return self.offsets.find_one({'_id': self._place(partition), 'offset': offset}) is not None

    def any_offset(self):
        return self.offsets.find_one({'_id': {'$regex': f'^{self.run_id}:'}}) is not None

    def _verify_total(self, expected, word):
        total = self.totals.find_one({'_id': f'{self.run_id}:{word}'})
        actual = (self.ledger.count_documents(self.run), total and total['count'])
        if actual != (expected, expected):
            raise AssertionError(f'예상 원장·집계 {expected}건, 실제 {actual}')

    def verify_example(self, count):
        """기본 검사의 이벤트 count건이 저장된 뒤, 구간 전체가 정해 둔 표와 같은지 봅니다."""
        self._verify_total(count, '커피')
        expected = {('커피', *window): number for window, number in EXPECTED_WINDOWS[count].items()}
        actual = {(row['target_word'], row['window_minutes'], f"{row['window_start']:%H:%M}",
                   f"{row['window_end']:%H:%M}"): row['count'] for row in self.windows.find(self.run)}
        if actual != expected:
            raise AssertionError(f'시간 구간 집계 불일치: 예상 {expected}, 실제 {actual}')

    def verify(self, *attempts):
        """받은 이벤트 전체와 원장, 누적, 1분·5분 구간이 같은지 봅니다."""
        self._verify_total(len(attempts), attempts[0]['target_word'])
        expected = {}
        for attempt in attempts:
            for window in _windows_of(attempt):
                expected[window] = expected.get(window, 0) + 1
            document = self._document(attempt)
            if self.ledger.find_one({'_id': document['_id']}) != document:
                raise AssertionError('수신한 이벤트가 규약 예시와 다릅니다.')
        actual = {(row['target_word'], row['window_minutes'], row['window_start'], row['window_end']): row['count']
                  for row in self.windows.find(self.run)}
        if actual != expected:
            raise AssertionError('수신한 이벤트의 1분·5분 집계가 요청 시각과 다릅니다.')


def _windows_of(attempt):
    """이벤트 시각이 들어가는 구간을 Spark를 쓰지 않고 따로 계산합니다."""
    moment = datetime.fromisoformat(attempt['occurred_at'])
    for minutes in WINDOW_MINUTES:
        start = moment.replace(minute=moment.minute // minutes * minutes, second=0, microsecond=0)
        yield attempt['target_word'], minutes, start, start + timedelta(minutes=minutes)
