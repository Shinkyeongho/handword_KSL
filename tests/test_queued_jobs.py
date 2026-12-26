"""Kafka로 연결한 작업: 접수 문서, 이벤트 발행(Outbox), 워커 처리, 통계 원장."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from fake_mongo import opened_client
from support import needs
from ksl.common.kafka import encode
from ksl.common.names import check_database, check_prefix, topics
from ksl.jobs.errors import ApiError, ProcessingError
from ksl.jobs.outbox import OutboxPublisher
from ksl.jobs.queued_service import JOBS, MAX_ACTIVE, QueuedJobService
from ksl.jobs.requests import FeatureRequestReader
from ksl.jobs.video_requests import VideoRequestReader
from ksl.jobs.worker import FeatureWorker, VideoWorker
from ksl.stats.event_rules import FEATURE_RULES, VIDEO_RULES
from ksl.stats.ledger import StatsLedger, event_fingerprint
from ksl.stats.stream import StatsStream, bind_checkpoint

CANDIDATE = {'class_id': 'coffee', 'display_name': '커피'}


class Producer:
    """보낸 메시지를 모으고 Kafka처럼 위치를 돌려줍니다."""

    def __init__(self):
        self.sent = []

    def send(self, topic, key, value):
        self.sent.append(SimpleNamespace(topic=topic, key=key, value=encode(value), partition=0, offset=len(self.sent)))
        return SimpleNamespace(get=lambda timeout: self.sent[-1])


class Predictor:
    model_hash = 'model-1'

    def predict(self, value):
        if 'error' in value:
            raise value['error'] if isinstance(value['error'], Exception) else RuntimeError(value['error'])
        return {'candidate': CANDIDATE, 'input': value}


@needs('pymongo')
class QueueCase(unittest.TestCase):
    def setUp(self):
        opened = opened_client()
        self.client, self.database = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        self.jobs = self.client[self.database][JOBS]
        self.publisher = OutboxPublisher(self.jobs, 'broker', 'test')
        self.service = QueuedJobService(self.client, Predictor(), FeatureRequestReader(validate=lambda value: None),
                                        self.publisher, self.database, '가득 찼습니다.')
        self.producer = Producer()

    def submit(self, key, **value):
        return self.service.submit({'client_request_id': key, 'input': value})[0]['sequence_id']

    def publish(self):
        """발행할 이벤트를 한 번 보내고 그 이벤트들을 돌려줍니다."""
        before = len(self.producer.sent)
        self.publisher.publish_once(self.producer)
        return self.producer.sent[before:]


class AcceptAndPublish(QueueCase):
    def test_job_input_and_event_are_saved_together(self):
        row = self.jobs.find_one({'_id': self.submit('one', x=1)})
        self.assertEqual((row['status'], row['input'], row['attempts'], row['model_sha256']),
                         ('queued', {'x': 1}, 0, 'model-1'))
        self.assertFalse(row['outbox']['request']['published'])

    def test_request_event_is_sent_once(self):
        sequence_id = self.submit('one')
        message, = self.publish()
        event = json.loads(message.value)
        self.assertEqual((message.topic, message.key), ('test.requested.v1', sequence_id.encode()))
        self.assertEqual((event['event_type'], event['sequence_id']), ('requested', sequence_id))
        saved = self.jobs.find_one({'_id': sequence_id})['outbox']['request']
        self.assertEqual((saved['published'], saved['partition'], saved['offset']), (True, 0, 0))
        self.assertEqual(self.publish(), [])

    def test_event_stays_when_kafka_does_not_answer(self):
        self.submit('one')

        def failed(topic, key, value):
            raise TimeoutError
        with self.assertRaises(TimeoutError):
            self.publisher.publish_once(SimpleNamespace(send=failed))
        self.assertEqual(len(self.publish()), 1)

    def test_another_event_of_the_same_job_is_not_marked_as_sent(self):
        """보내는 사이에 문서의 이벤트가 바뀌었으면, 보낸 것은 이전 이벤트이므로 표시하지 않습니다."""
        sequence_id, send = self.submit('one'), self.producer.send

        def changed(topic, key, value):
            self.jobs.update_one({'_id': sequence_id}, {'$set': {'outbox.request.event_id': 'new'}})
            return send(topic, key, value)
        self.publisher.publish_once(SimpleNamespace(send=changed))
        self.assertFalse(self.jobs.find_one({'_id': sequence_id})['outbox']['request']['published'])

    def test_publisher_connects_again_after_a_failure(self):
        self.submit('one')
        failures, closed, connections = [], [], []

        def failed(topic, key, value):
            failures.append(topic)
            if len(failures) > 1:
                self.publisher.stop_event.set()
            raise TimeoutError

        def close(timeout):
            closed.append(timeout)
        self.producer.close = close

        def connect(broker, **options):
            connections.append(broker)
            if len(connections) == 1:
                return SimpleNamespace(send=failed, close=close)
            self.publisher.stop_event.set()
            return self.producer
        self.publisher.connect = connect
        with mock.patch('ksl.jobs.outbox.INTERVAL_SECONDS', 0), self.assertLogs(level='WARNING'):
            self.publisher._loop()
        self.assertEqual((len(failures), len(connections), len(closed)), (1, 2, 2))

    def test_repeat_and_conflict(self):
        first = self.submit('one', x=1)
        self.assertEqual(self.submit('one', x=1), first)
        with self.assertRaises(ApiError) as caught:
            self.submit('one', x=2)
        self.assertEqual(caught.exception.status, 409)

    def test_queue_limit_and_shutdown(self):
        for number in range(MAX_ACTIVE):
            self.jobs.insert_one({'_id': str(number), 'client_request_id': str(number), 'status': 'queued'})
        with self.assertRaises(ApiError) as full:
            self.submit('one')
        self.assertEqual((full.exception.code, full.exception.message), ('QUEUE_FULL', '가득 찼습니다.'))
        self.service.closed = True
        with self.assertRaises(ApiError) as closed:
            self.submit('two')
        self.assertEqual(closed.exception.code, 'SHUTTING_DOWN')

    def test_unknown_job(self):
        with self.assertRaises(ApiError) as caught:
            self.service.get('none')
        self.assertEqual(caught.exception.code, 'JOB_NOT_FOUND')


class Work(QueueCase):
    worker_class = FeatureWorker

    def setUp(self):
        super().setUp()
        self.worker = self.worker_class(self.client, Predictor(), None, self.database)
        self.worker.report = lambda sequence_id, error: None

    def rejected(self):
        return [row['reason'] for row in self.client[self.database]['rejected_events'].find({})]

    def test_result_and_result_event_are_saved_together(self):
        sequence_id = self.submit('one', x=1)
        message, = self.publish()
        self.worker.handle(message)
        row = self.jobs.find_one({'_id': sequence_id})
        self.assertEqual((row['status'], row['attempts'], row['consumed']['offset']), ('completed', 1, 0))
        event = json.loads(self.publish()[0].value)
        self.assertEqual((event['event_type'], event['status'], event['candidate']),
                         ('completed', 'completed', CANDIDATE))
        self.assertEqual(self.service.get(sequence_id)['result']['input'], {'x': 1})

    def test_finished_job_is_not_processed_again(self):
        sequence_id = self.submit('one')
        message, = self.publish()
        self.worker.handle(message)
        saved = self.jobs.find_one({'_id': sequence_id})
        self.worker.handle(message)
        self.assertEqual(self.jobs.find_one({'_id': sequence_id}), saved)

    def test_interrupted_job_is_processed_again(self):
        sequence_id = self.submit('one')
        message, = self.publish()
        interrupted = {'status': 'processing', 'run_token': 'old', 'attempts': 1}
        self.jobs.update_one({'_id': sequence_id}, {'$set': interrupted})
        self.worker.handle(message)
        row = self.jobs.find_one({'_id': sequence_id})
        self.assertEqual((row['status'], row['attempts']), ('completed', 2))

    def test_failures_keep_their_code(self):
        cases = {'text': ('unexpected', self.worker_class.failure_code),
                 'known': (ProcessingError('NO_HANDS'), 'NO_HANDS')}
        for key, (error, code) in cases.items():
            with self.subTest(case=key):
                self.worker.predictor.predict = lambda value, error=error: Predictor().predict({'error': error})
                sequence_id = self.submit(key)
                self.worker.handle(self.publish()[0])
                self.assertEqual(self.service.get(sequence_id)['error'], {'code': code})
                event = json.loads(self.publish()[0].value)
                self.assertEqual((event['event_type'], event['candidate'], event['error_code']), ('failed', None, code))

    def test_other_model_version_is_refused(self):
        sequence_id = self.submit('one')
        message, = self.publish()
        self.worker.predictor.model_hash = 'model-2'
        self.worker.handle(message)
        self.assertEqual(self.service.get(sequence_id)['error'], {'code': 'MODEL_VERSION_MISMATCH'})

    def test_event_from_another_model_version_is_refused(self):
        sequence_id = self.submit('one')
        message, = self.publish()
        message.value = encode({**json.loads(message.value), 'model_sha256': 'model-2'})
        self.worker.handle(message)
        self.assertEqual(self.service.get(sequence_id)['error'], {'code': 'MODEL_VERSION_MISMATCH'})

    def test_first_reason_is_kept_when_a_wrong_event_comes_again(self):
        for value in (b'{', b'[]'):
            self.worker.handle(SimpleNamespace(topic='t', partition=0, offset=1, value=value))
        reason, = self.rejected()
        self.assertNotEqual(reason, '이벤트 형식 불일치')

    def test_wrong_events_are_recorded_and_skipped(self):
        self.submit('one')
        message, = self.publish()
        event = json.loads(message.value)
        values = (b'{', b'[]', encode({**event, 'schema_version': 'v0'}), encode({**event, 'sequence_id': 'none'}),
                  encode({**event, 'event_id': 'other'}))
        for offset, value in enumerate(values, 10):
            self.worker.handle(SimpleNamespace(topic='t', partition=0, offset=offset, value=value))
        reasons = self.rejected()
        self.assertEqual(len(reasons), 5)
        self.assertEqual(reasons[1:], ['이벤트 형식 불일치', '이벤트 형식 불일치', self.worker_class.missing_job,
                                       self.worker_class.wrong_event])

    def test_worker_stops_when_another_worker_took_the_job(self):
        sequence_id = self.submit('one')
        message, = self.publish()

        def taken(value):
            self.jobs.update_one({'_id': sequence_id}, {'$set': {'run_token': 'other'}})
            return {}
        self.worker.predictor.predict = taken
        with self.assertRaises(RuntimeError):
            self.worker.handle(message)

    def test_offset_is_committed_only_after_saving(self):
        messages, steps = ['a', 'b'], []

        def handle(message):
            steps.append(message)
            if message == 'b':
                raise RuntimeError('저장 실패')
        self.worker.handle = handle
        self.worker.consumer = SimpleNamespace(
            poll=lambda **options: {0: messages}, commit=lambda: steps.append('commit'),
            close=lambda autocommit: steps.append(autocommit))
        with self.assertRaises(RuntimeError):
            self.worker.run()
        self.assertEqual(steps, ['a', 'commit', 'b', False])


class VideoWork(Work):
    """영상 워커는 실패 코드와 거부 이유만 다르고 나머지 규칙은 같습니다."""
    worker_class = VideoWorker


class VideoRequests(unittest.TestCase):
    def setUp(self):
        record = {'sha256': 'video-hash', 'video_info': {'frames': 90}}
        self.reader = VideoRequestReader(SimpleNamespace(get=lambda file_id: (record, None)), 'v1', 'pipeline-hash')

    def read(self, **changes):
        return self.reader.read({'client_request_id': 'one', 'file_id': 'file', **changes})

    def test_whole_video_is_the_default(self):
        request = self.read()
        self.assertEqual(request.value, {'file_id': 'file', 'video_sha256': 'video-hash', 'pipeline_version': 'v1',
                                         'frame_interval': {'start': 1, 'end': 90}, 'pipeline_sha256': 'pipeline-hash'})
        self.assertEqual(self.read(frame_interval={'start': 1, 'end': 90}).fingerprint, request.fingerprint)
        self.assertNotEqual(self.read(frame_interval={'start': 2, 'end': 90}).fingerprint, request.fingerprint)

    def test_wrong_fields(self):
        for changes, code in ((dict(extra=1), 'INVALID_REQUEST'), (dict(file_id=3), 'INVALID_FILE_ID'),
                              *((dict(frame_interval=value), 'INVALID_FRAME_INTERVAL') for value in (
                                  None, {}, {'start': 1}, {'start': 0, 'end': 5}, {'start': 6, 'end': 5},
                                  {'start': 1, 'end': 91}, {'start': True, 'end': 5}, {'start': 1., 'end': 5}))):
            with self.subTest(changes=changes), self.assertRaises(ApiError) as caught:
                self.read(**changes)
            self.assertEqual((caught.exception.status, caught.exception.code), (422, code))


class Names(unittest.TestCase):
    def test_database_and_prefix(self):
        check_database('ksl_demo_jobs_v1')
        check_prefix('ksl.video-1')
        for name in ('jobs', 'ksl_demo_', 'ksl_demo_a-b', 'ksl_demo_' + 'a' * 49, 'ksl_demo_a\n'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_database(name)
        for prefix in ('', 'a b', '한글', 'a' * 101):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                check_prefix(prefix)
        self.assertEqual(topics('p'), {'requested': 'p.requested.v1', 'completed': 'p.completed.v1',
                                       'failed': 'p.failed.v1'})


def result_event(number=1, kind='completed', **changes):
    return {'schema_version': 'sign-recognition-event-v1', 'event_id': f'event-{number}',
            'sequence_id': f'job-{number}', 'event_type': kind, 'status': kind,
            'candidate': CANDIDATE if kind == 'completed' else None, **changes}


class EventRules(unittest.TestCase):
    def accepted(self, rules, event, topic='p.completed.v1'):
        try:
            return rules.read(topic, json.dumps(event))[1]
        except ValueError as error:
            return str(error)

    def test_rules_shared_by_both_streams(self):
        wrong_kind, done, failed = '이벤트 종류·상태·버전 불일치', 'p.completed.v1', 'p.failed.v1'
        for rules in (FEATURE_RULES, VIDEO_RULES):
            for event, topic, expected in (
                    (result_event(), done, 'completed'), (result_event(kind='failed'), failed, 'failed'),
                    (result_event(), failed, wrong_kind), (result_event(status='failed'), done, wrong_kind),
                    (result_event(schema_version='v0'), done, wrong_kind), ([], done, wrong_kind),
                    (result_event(event_id=''), done, '이벤트·작업 ID 누락'),
                    (result_event(sequence_id=3), done, '이벤트·작업 ID 누락'),
                    (result_event(candidate=None), done, '단어 후보 누락'),
                    (result_event(candidate={'class_id': 'coffee'}), done, '단어 후보 누락')):
                with self.subTest(rules=rules, event=event, topic=topic):
                    self.assertEqual(self.accepted(rules, event, topic), expected)

    def test_only_video_rules_refuse_empty_names_and_failed_candidates(self):
        empty = result_event(candidate={'class_id': '', 'display_name': ''})
        failed = result_event(kind='failed', candidate=CANDIDATE)
        self.assertEqual(self.accepted(FEATURE_RULES, empty), 'completed')
        self.assertEqual(self.accepted(VIDEO_RULES, empty), '단어 후보 누락')
        self.assertEqual(self.accepted(FEATURE_RULES, failed, 'p.failed.v1'), 'failed')
        self.assertEqual(self.accepted(VIDEO_RULES, failed, 'p.failed.v1'), '실패 이벤트에 단어 후보가 포함됐습니다.')


@needs('pymongo')
class Ledger(unittest.TestCase):
    def setUp(self):
        opened = opened_client()
        client, name = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        self.database = client[name]
        self.ledger = StatsLedger(self.database, VIDEO_RULES)

    @staticmethod
    def row(event, offset=0):
        return SimpleNamespace(topic='p.completed.v1', partition=0, offset=offset, event_epoch=1.7e9 + offset,
                               value=json.dumps(event))

    def test_redelivered_event_is_stored_once_with_its_first_time(self):
        self.ledger.add(self.row(result_event(), 0), 0)
        first = self.database['event_ledger'].find_one({'_id': 'event-1'})
        self.ledger.add(self.row(result_event(), 5), 1)
        self.assertEqual(self.database['event_ledger'].count_documents({}), 1)
        self.assertEqual(self.database['event_ledger'].find_one({'_id': 'event-1'}), first)
        self.assertEqual((first['class_id'], first['source']['offset']), ('coffee', 0))

    def test_changed_content_or_second_result_stops_the_stream(self):
        self.ledger.add(self.row(result_event()), 0)
        with self.assertRaisesRegex(RuntimeError, '내용이 변경'):
            self.ledger.add(self.row(result_event(candidate={'class_id': 'milk', 'display_name': '우유'})), 1)
        with self.assertRaisesRegex(RuntimeError, '다른 최종 이벤트'):
            self.ledger.add(self.row(result_event(event_id='event-2')), 1)

    def test_wrong_event_is_kept_with_a_reason(self):
        for value in ('{', '[]', None):
            self.ledger.add(SimpleNamespace(topic='t', partition=1, offset=7, value=value), 3)
        rejected, = self.database['rejected_events'].find({})
        self.assertEqual((rejected['_id'], rejected['batch_id']), ('t:1:7', 3))
        self.assertEqual(self.ledger.documents(), [])

    def test_ledger_over_the_limit_is_not_counted_partially(self):
        self.ledger.add(self.row(result_event(1)), 0)
        self.ledger.add(self.row(result_event(2)), 0)
        with mock.patch('ksl.stats.ledger.MAX_DOCUMENTS', 2):
            self.assertEqual(len(self.ledger.documents()), 2)
        with mock.patch('ksl.stats.ledger.MAX_DOCUMENTS', 1), self.assertRaisesRegex(RuntimeError, '10,000건 한도'):
            self.ledger.documents()

    def test_progress_never_goes_back(self):
        for offsets in ((3, 9, 4), (5,)):
            self.ledger.save_progress([self.row({}, offset) for offset in offsets], 1, 2)
        self.assertEqual(self.database['source_offsets'].find_one({'_id': 'p.completed.v1:0'})['offset'], 9)

    def test_fingerprint_ignores_key_order(self):
        event = result_event()
        self.assertEqual(event_fingerprint(event), event_fingerprint(dict(reversed(event.items()))))


class Checkpoint(unittest.TestCase):
    def test_checkpoint_belongs_to_one_broker_topic_and_database(self):
        stream = StatsStream('app', VIDEO_RULES, 'broker', 'prefix', 'database', Path('x'))
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / 'checkpoint'
            bind_checkpoint(place, stream.binding)
            bind_checkpoint(place, stream.binding)
            for name in stream.binding:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    bind_checkpoint(place, {**stream.binding, name: 'other'})

    def test_stream_reads_both_result_topics_from_the_start(self):
        options = StatsStream('app', VIDEO_RULES, 'broker', 'prefix', 'database', Path('x')).source_options
        self.assertEqual(options['subscribe'], 'prefix.completed.v1,prefix.failed.v1')
        self.assertEqual((options['startingOffsets'], options['failOnDataLoss']), ('earliest', 'true'))


if __name__ == '__main__':
    unittest.main()
