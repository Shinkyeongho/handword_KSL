"""학습 이벤트 검사 도구: 옵션 조합, 모의 API, Kafka 행 확인, MongoDB 저장과 대조."""
import contextlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.error import HTTPError

from fake_mongo import opened_client
import golden_inputs as inputs
from support import needs
from ksl.events import requests, targets
from ksl.events.attempt import example, validate_attempt
from ksl.events.options import build_parser, problems
from ksl.events.probe_api import ATTEMPT_ENDPOINT, TEAM_ENDPOINT, post_to_probe
from ksl.events.store import AttemptStore
from ksl.events.stream import wait_for
from ksl.events.wire import AttemptWire, LiveTeamWire, TeamWire

TEAM_ID = '7b1f2c3d-0000-4000-8000-000000000001'
LIVE = ('--team-receive-id', TEAM_ID, '--team-topic', 'topic')


def team_batch():
    return inputs.team_batches()[0]


class Options(unittest.TestCase):
    def first_problem(self, *words):
        return next(problems(build_parser('').parse_args(list(map(str, words)))), None)

    def test_valid_combinations(self):
        for words in ((), ('--receive-id', 'a'), ('--aws-tunnel',), LIVE, (*LIVE, '--aws-tunnel'),
                      (*LIVE, '--team-partition', 0, '--team-offsets', 3, 4), ('--team-api-probe', 'a.json'),
                      ('--team-api-probe', 'a.json', '--verify-team-restart', '--verify-team-rejections'),
                      (*LIVE, '--mongo-host', 'host', '--mongo-ca-file', __file__)):
            with self.subTest(words=words):
                self.assertIsNone(self.first_problem(*words))

    def test_wrong_combinations(self):
        together = '--team-partition과 --team-offsets를 함께 입력하세요.'
        numbers = '팀 수신 검사에서 0 이상의 파티션과 오프셋을 입력하세요.'
        mongo = '팀 수신 검사에서 --mongo-host와 --mongo-ca-file을 함께 사용하세요.'
        extra = '팀 추가 검사에는 --team-api-probe가 필요합니다.'
        local = '--team-api-probe는 로컬 Kafka와 MongoDB에서 실행하세요.'
        for expected, words in (
                (together, (*LIVE, '--team-partition', 0)), (together, (*LIVE, '--team-offsets', 1)),
                (numbers, ('--team-partition', 0, '--team-offsets', 1)),
                (numbers, (*LIVE, '--team-partition', -1, '--team-offsets', 1)),
                (numbers, (*LIVE, '--team-partition', 0, '--team-offsets', 1, -1)),
                ('같은 Kafka 오프셋을 여러 번 지정할 수 없습니다.', (*LIVE, '--team-partition', 0, '--team-offsets', 1, 1)),
                (mongo, (*LIVE, '--mongo-host', 'host')), (mongo, (*LIVE, '--mongo-ca-file', __file__)),
                (mongo, ('--mongo-host', 'host', '--mongo-ca-file', __file__)),
                (mongo, (*LIVE, '--aws-tunnel', '--mongo-host', 'host', '--mongo-ca-file', __file__)),
                ('--mongo-ca-file의 공개 CA 파일을 찾을 수 없습니다.',
                 (*LIVE, '--mongo-host', 'host', '--mongo-ca-file', '없는 파일')),
                ('--team-receive-id에 요청에 사용한 event_id UUID를 입력하세요.', ('--team-receive-id', 'a')),
                ('--team-topic에 확인한 Kafka 테스트 토픽 하나를 입력하세요.', LIVE[:2]),
                ('--team-topic에 확인한 Kafka 테스트 토픽 하나를 입력하세요.', (*LIVE[:3], 'a,b')),
                ('--lookback-minutes는 1 이상이어야 합니다.', (*LIVE, '--lookback-minutes', 0)),
                ('--team-topic은 --team-receive-id 검사에 사용하세요.', ('--team-topic', 'topic')),
                (extra, ('--verify-team-retry',)), (extra, ('--verify-team-restart',)),
                (extra, ('--verify-team-rejections',)), (local, ('--team-api-probe', 'a', '--aws-tunnel')),
                (local, ('--team-api-probe', 'a', '--broker', 'other:9092'))):
            with self.subTest(words=words):
                self.assertEqual(self.first_problem(*words), expected)


class ProbeApi(unittest.TestCase):
    def post(self, body, endpoint=ATTEMPT_ENDPOINT):
        self.published = []

        def publish(event):
            self.published.append(event)
            return SimpleNamespace(partition=0, offset=7)
        return post_to_probe(body if isinstance(body, bytes) else json.dumps(body).encode(), publish, endpoint)

    def refused(self, body, status, endpoint=ATTEMPT_ENDPOINT):
        with self.assertRaises(HTTPError) as caught:
            self.post(body, endpoint)
        with caught.exception as error:
            self.assertEqual(error.code, status)
        self.assertEqual(self.published, [])

    def test_attempt_gets_an_id_and_a_kafka_place(self):
        body = {name: value for name, value in example('x').items() if name not in ('schema_version', 'event_id')}
        receipt = self.post(body)
        event, = self.published
        self.assertEqual(receipt, {'event_id': event['event_id'], 'partition': 0, 'offset': 7})
        self.assertTrue(event['event_id'].startswith('api-probe-'))
        self.refused({**body, 'event_id': 'x'}, 400)
        self.refused({**body, 'target_word': '물'}, 400)
        self.refused(b'{', 400)
        self.refused(b' ' * 4097, 400)

    def test_team_batch_is_published_with_both_times(self):
        batch = team_batch()
        batch['events'][0]['note'] = None
        receipt = self.post(batch, TEAM_ENDPOINT)
        event, = self.published
        self.assertEqual((event['sent_at'], event['received_at']), (batch['sent_at'], receipt['received_at']))
        self.assertNotIn('note', event)
        self.refused({**batch, 'count': 2}, 422, TEAM_ENDPOINT)

    def test_kafka_failure_is_503(self):
        def failed(event):
            raise TimeoutError
        with self.assertRaises(HTTPError) as caught:
            post_to_probe(json.dumps(team_batch()).encode(), failed, TEAM_ENDPOINT)
        with caught.exception as error:
            self.assertEqual((error.code, json.load(error)), (503, {'error': 'Kafka publish failed: TimeoutError'}))


class TeamRequests(unittest.TestCase):
    def setUp(self):
        sent = self.sent = []

        def publish(producer, topic, event, key):
            sent.append((topic, event[key], event))
            return SimpleNamespace(partition=0, offset=len(sent))
        for name, value in (('publish', publish), ('producer_client', lambda broker: contextlib.nullcontext())):
            patch = mock.patch.object(requests, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def request(self, batch=None, **options):
        return requests.TeamRequest(json.dumps(batch or team_batch()).encode(), 'broker', **options)

    def test_event_id_is_new_for_every_check(self):
        first, second = self.request(), self.request()
        self.assertNotEqual(first.event['event_id'], second.event['event_id'])
        self.assertEqual(first.event_ids, [first.event['event_id']])

    def test_first_event_repeat_and_next_event(self):
        request = self.request(restart=True)
        self.assertTrue(request.repeated)
        with contextlib.redirect_stdout(io.StringIO()):
            expected = request.send_first()
        self.assertEqual(request.send()['event_id'], expected['event_id'])
        added = request.send_next()
        self.assertEqual([added['event_id'], expected['event_id']], request.event_ids[::-1])
        topic, key, event = self.sent[-1]
        self.assertEqual((topic, key), ('ksl.demo.team-contract-test.v1', request.user_id))
        self.assertEqual((event['seq'], event['attempt']), (request.event['seq'] + 1, request.event['attempt'] + 1))

    def test_three_wrong_requests_never_reach_kafka(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.request().check_refusals()
        self.assertEqual((output.getvalue().count('HTTP 422 / Kafka 발행 호출 0회'), self.sent), (3, []))

    def test_unreadable_example_stops_with_a_reason(self):
        for body in (b'{', b'{}', b'{"events": []}', b'[]'):
            with self.subTest(body=body), self.assertRaisesRegex(requests.CheckStopped, '예시 JSON'):
                requests.TeamRequest(body, 'broker')

    def test_refused_request_stops_with_the_http_status(self):
        batch = team_batch()
        batch['events'][0]['outcome'] = 'wrong'
        with self.assertRaisesRegex(requests.CheckStopped, 'HTTP 422'):
            self.request(batch).send()


class Row(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


class KafkaRows(unittest.TestCase):
    """행마다 확인하는 내용이 이벤트를 보낸 곳에 따라 다릅니다."""

    def setUp(self):
        self.receipt = {'sent_at': '2026-11-20T04:05:07Z', 'received_at': '2026-11-20T04:05:08Z'}
        self.team = dict(message_key='user', user_id='user', event_type='recognition_result', source='practice',
                         **self.receipt)

    def message(self, wire, **changes):
        row = Row(**{**example('one'), **changes})
        try:
            return wire.to_attempt(row)['event_id']
        except ValueError as error:
            return str(error)

    def test_own_event(self):
        self.assertEqual(self.message(AttemptWire(), message_key='one'), 'one')
        self.assertIn('event_id와 다릅니다', self.message(AttemptWire(), message_key='two'))

    def test_probe_event(self):
        wire = TeamWire('user', self.receipt, repeated=False)
        self.assertEqual(self.message(wire, **self.team), 'one')
        for change, reason in (({'message_key': 'x'}, 'user_id와 다릅니다'),
                               ({'user_id': 'x', 'message_key': 'x'}, 'user_id와 다릅니다'),
                               ({'sent_at': 'x'}, 'sent_at 또는'), ({'received_at': None}, 'sent_at 또는'),
                               ({'received_at': 'x'}, 'received_at이 다릅니다')):
            with self.subTest(change=change):
                self.assertIn(reason, self.message(wire, **{**self.team, **change}))
        self.assertEqual(self.message(TeamWire('user', self.receipt, repeated=True),
                                      **{**self.team, 'received_at': 'x'}), 'one')

    def test_live_event(self):
        self.assertEqual(self.message(LiveTeamWire(), **self.team), 'one')
        for change in ({'source': 'free'}, {'event_type': 'retry'}, {'user_id': None}, {'message_key': 'x'},
                       {'sent_at': '어제'}, {'received_at': None}, {'schema_version': 2}):
            with self.subTest(change=change):
                self.assertNotEqual(self.message(LiveTeamWire(), **{**self.team, **change}), 'one')


@needs('pymongo')
class Store(unittest.TestCase):
    def setUp(self):
        opened = opened_client()
        client, name = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        self.store = AttemptStore(client[name], 'run', 'test_')
        self.attempt = validate_attempt(example('one', occurred_at='2026-11-20T01:07:59.5Z'))

    def save(self, *windows, total=1):
        """Spark가 센 결과를 저장합니다. windows는 (분, 시작 시각의 분, 건수)입니다."""
        rows = [Row(target_word='커피', count=total, window_minutes=0)]
        for minutes, start, count in windows:
            first = int(datetime(2026, 11, 20, 1, start, tzinfo=timezone.utc).timestamp())
            rows.append(Row(target_word='커피', count=count, window_minutes=minutes, start_epoch=first,
                            end_epoch=first + minutes * 60))
        self.store.save_counts(rows)

    def test_saved_counts_match_the_event_time(self):
        self.store.add(self.attempt)
        self.store.add(self.attempt)
        self.save((1, 7, 1), (5, 5, 1))
        self.store.verify(self.attempt)

    def test_wrong_window_count_or_content_is_found(self):
        self.store.add(self.attempt)
        self.save((1, 8, 1), (5, 5, 1))
        with self.assertRaisesRegex(AssertionError, '집계가 요청 시각과'):
            self.store.verify(self.attempt)
        with self.assertRaisesRegex(AssertionError, '규약 예시와'):
            self.store.verify({**self.attempt, 'predicted_word': None})
        self.save(total=2)
        with self.assertRaisesRegex(AssertionError, '예상 원장'):
            self.store.verify(self.attempt)

    def test_same_id_with_other_content_is_refused(self):
        self.store.add(self.attempt)
        with self.assertRaises(ValueError):
            self.store.add({**self.attempt, 'predicted_word': None})

    def test_example_windows(self):
        times = ('01:00:10', '01:01:00', '01:05:00')
        windows = {1: [(1, 0, 1), (5, 0, 1)], 2: [(1, 0, 1), (1, 1, 1), (5, 0, 2)],
                   3: [(1, 0, 1), (1, 1, 1), (1, 5, 1), (5, 0, 2), (5, 5, 1)]}
        for count, time in enumerate(times, 1):
            self.store.add(validate_attempt(example(f'e{count}', occurred_at=f'2026-11-20T{time}Z')))
            self.save(*windows[count], total=count)
            self.store.verify_example(count)
        with self.assertRaises(AssertionError):
            self.store.verify_example(2)

    def test_offsets(self):
        self.assertFalse(self.store.any_offset())
        self.store.save_offsets({0: 5})
        self.store.save_offsets({0: 3})
        self.assertTrue(self.store.any_offset())
        self.assertEqual([self.store.reached(0, offset) for offset in (4, 5, 6)], [True, True, False])
        self.assertEqual([self.store.stopped_at(0, offset) for offset in (4, 5)], [False, True])
        self.assertFalse(self.store.reached(1, 0))


class Waiting(unittest.TestCase):
    def test_stopped_query_is_reported_before_the_timeout(self):
        with self.assertRaisesRegex(RuntimeError, 'Spark 오류'):
            wait_for(SimpleNamespace(exception=lambda: 'Spark 오류'), lambda: False, 60, '')
        with self.assertRaisesRegex(TimeoutError, '아직'):
            wait_for(SimpleNamespace(exception=lambda: None), lambda: False, 0, '아직')


class MongoTargets(unittest.TestCase):
    def test_each_target_uses_its_own_database(self):
        with tempfile.TemporaryDirectory() as folder:
            ca_file = Path(folder) / 'ca.crt'
            local, tunnel, private = (targets.local_target(), targets.tunnel_target(),
                                      targets.private_link_target('host', ca_file))
        self.assertEqual((local.database, local.prefix, local.login), ('ksl_demo_learning_attempt_local_v1', '', False))
        for target in (tunnel, private):
            self.assertEqual((target.database, target.prefix, target.login),
                             ('ksl_demo_video_stream_stats_aws_v1', 'learning_attempt_test_', True))
        self.assertEqual((tunnel.options['host'], tunnel.options['port']), ('127.0.0.1', 27018))
        self.assertEqual((private.options['host'], private.options['tls']), ('host', True))
        self.assertNotIn('host', repr(private))


if __name__ == '__main__':
    unittest.main()
