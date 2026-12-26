"""Spark로 센 단어별·시간 구간별 건수입니다. Spark와 Java가 있는 환경에서만 실행합니다."""
from datetime import datetime, timezone
import json
import shutil
import unittest

from support import needs
from ksl.events.spark import LOCAL_DRIVER, count_attempts, local_session
from ksl.events.wire import AttemptWire, LiveTeamWire, TeamWire, select_events
from ksl.stats.counts import count_events


def moment(minute, second=0):
    return datetime(2026, 11, 20, 1, minute, second, tzinfo=timezone.utc)


def event(word, minute, second=0, status='completed'):
    return {'class_id': word, 'display_name': word.upper(), 'status': status, 'event_time': moment(minute, second)}


@needs('pyspark')
@unittest.skipUnless(shutil.which('java'), 'Java가 없습니다.')
class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = local_session('KSL test', LOCAL_DRIVER)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_failed_events_are_only_in_the_status_totals(self):
        tables = count_events(self.spark, [event('coffee', 0, 59), event('coffee', 1), event('milk', 1, 30),
                                           event('coffee', 1, 5, 'failed')])
        self.assertEqual({row['_id']: row['count'] for row in tables['status_totals']}, {'completed': 3, 'failed': 1})
        self.assertEqual({row['_id']: row['count'] for row in tables['word_totals']}, {'coffee': 2, 'milk': 1})
        windows = {(row['class_id'], row['window_start'].minute): row['count'] for row in tables['word_windows_1m']}
        self.assertEqual(windows, {('coffee', 0): 1, ('coffee', 1): 1, ('milk', 1): 1})
        for row in tables['word_windows_1m']:
            self.assertEqual((row['window_end'] - row['window_start']).total_seconds(), 60)

    def test_attempts_in_one_and_five_minute_windows(self):
        rows = count_attempts(self.spark, [('커피', '2026-11-20T01:00:10.000Z'), ('커피', '2026-11-20T01:04:59.999Z'),
                                           ('커피', '2026-11-20T01:05:00.000Z')])
        base = int(moment(0).timestamp())
        counts = {(row.window_minutes, row.start_epoch and (row.start_epoch - base) // 60): row['count']
                  for row in rows}
        self.assertEqual(counts, {(0, None): 3, (1, 0): 1, (1, 4): 1, (1, 5): 1, (5, 0): 2, (5, 5): 1})

    def selected(self, wire, events, **scope):
        """Kafka에서 읽은 것과 같은 모양의 행에서 고른 (파티션 안의 위치, 단어)입니다."""
        rows = [(0, offset, b'key', json.dumps(value).encode()) for offset, value in enumerate(events)]
        records = self.spark.createDataFrame(rows, 'partition INT, offset LONG, key BINARY, value BINARY')
        return [(row.offset, row.target_word) for row in select_events(records, wire, **scope).collect()]

    def test_probe_reads_only_recognition_results_from_practice(self):
        event = {'schema_version': 1, 'event_id': 'one', 'event_type': 'recognition_result', 'source': 'practice',
                 'word': '감사'}
        events = [event, {**event, 'event_type': 'retry'}, {**event, 'source': 'free'}, {**event, 'event_id': 'two'},
                  {**event, 'schema_version': 2}]
        self.assertEqual(self.selected(TeamWire('user', {}, False), events, event_ids=['one']), [(0, '감사')])
        # 실제 토픽을 볼 때는 모두 읽어서, 거부한 이유를 알립니다.
        self.assertEqual([offset for offset, _ in self.selected(LiveTeamWire(), events, event_ids=['one'])],
                         [0, 1, 2, 4])

    def test_own_events_are_selected_by_run(self):
        event = {'schema_version': 1, 'run_id': 'a', 'event_id': 'one', 'target_word': '커피'}
        self.assertEqual(self.selected(AttemptWire(), [{**event, 'run_id': 'b'}, event], run_id='a'), [(1, '커피')])


if __name__ == '__main__':
    unittest.main()
