"""작업 접수 서비스: 요청 검사, 중복 방지, 대기열, 실패, 재시작, HTTP 응답."""
import http.client
import json
from pathlib import Path
import runpy
import tempfile
import threading
import unittest
from unittest import mock

from fake_mongo import opened_client
from support import EXPERIMENTS, needs
from ksl.checks.job_service import ANY_INPUT, ControlledPredictor, wait_finished
from ksl.jobs.errors import ApiError, DuplicateRequest, storage_unavailable
from ksl.jobs.local_service import LocalJobService
from ksl.jobs.mongo_store import MongoJobStore
from ksl.jobs.records import new_row, public
from ksl.jobs.requests import FeatureRequestReader, JobRequest, request_fingerprint, request_key, reuse
from ksl.jobs.sqlite_store import SqliteJobStore
from ksl.serving.job_server import JobServer


def payload(key, **value):
    return {'client_request_id': key, 'input': value}


def job_request(key='key', value=1):
    return JobRequest(key, value, request_fingerprint(value))


class RequestRules(unittest.TestCase):
    def refused(self, status, code, action):
        with self.assertRaises(ApiError) as caught:
            action()
        self.assertEqual((caught.exception.status, caught.exception.code), (status, code))

    def test_request_key_format(self):
        self.assertEqual(request_key({'client_request_id': 'A_b-9' * 16}, ''), 'A_b-9' * 16)
        for key in (None, 3, '', 'a b', '한글', 'a' * 81, 'a\n'):
            with self.subTest(key=key):
                self.refused(422, 'INVALID_REQUEST', lambda: request_key({'client_request_id': key}, ''))

    def test_reader_uses_the_given_validation(self):
        def refuse(value):
            raise ValueError('이유')
        self.refused(422, 'INVALID_FEATURE_INPUT', lambda: FeatureRequestReader(validate=refuse).read(payload('a')))
        self.refused(422, 'INVALID_REQUEST', lambda: FeatureRequestReader().read(['a']))
        self.assertEqual(ANY_INPUT.read(payload('a', x=1)).fingerprint, request_fingerprint({'x': 1}))

    def test_values_that_are_not_json_are_refused(self):
        self.refused(422, 'INVALID_FEATURE_INPUT', lambda: ANY_INPUT.read(payload('a', x=float('nan'))))

    def test_same_key_with_other_input_is_a_conflict(self):
        row = new_row(job_request(value=1))
        self.assertIs(reuse(row, job_request(value=1)), row)
        self.refused(409, 'IDEMPOTENCY_CONFLICT', lambda: reuse(row, job_request(value=2)))

    def test_public_record_hides_internal_fields(self):
        row = {**new_row(job_request()), 'input': 'secret', 'run_token': 'secret', 'error_code': 'INFERENCE_FAILED'}
        shown = public(row)
        self.assertEqual(set(shown), {'schema_version', 'sequence_id', 'client_request_id', 'status', 'created_at',
                                      'updated_at', 'result', 'error'})
        self.assertEqual(shown['error'], {'code': 'INFERENCE_FAILED'})


class StoreRules:
    """SQLite와 MongoDB 저장소가 같은 약속을 지키는지 봅니다. open_store만 다릅니다."""

    def open_store(self):
        raise NotImplementedError

    def setUp(self):
        self.engine = ControlledPredictor()
        self.store = self.open_store()

    def service(self, **options):
        service = LocalJobService(self.store, self.engine, ANY_INPUT, **options)
        self.addCleanup(service.executor.shutdown)
        self.addCleanup(self.engine.release.set)
        return service

    def test_insert_find_and_update(self):
        row = new_row(job_request('first', {'x': 1}))
        self.store.insert(row)
        self.assertEqual(self.store.find(row['_id']), row)
        self.assertEqual(self.store.find_key('first'), row)
        self.assertIsNone(self.store.find('none'))
        self.store.update(row['_id'], 'completed', result={'후보': '커피'})
        saved = self.store.find(row['_id'])
        self.assertEqual((saved['status'], saved['result'], saved['error_code']), ('completed', {'후보': '커피'}, None))

    def test_result_with_nan_is_not_saved(self):
        row = new_row(job_request())
        self.store.insert(row)
        with self.assertRaises(ValueError):
            self.store.update(row['_id'], 'completed', result={'x': float('nan')})

    def test_waiting_and_running_jobs_fail_after_a_restart(self):
        rows = {status: {**new_row(job_request(status)), 'status': status}
                for status in ('queued', 'processing', 'completed')}
        for row in rows.values():
            self.store.insert(row)
        service = self.service()
        errors = {status: service.get(row['_id'])['error'] for status, row in rows.items()}
        self.assertEqual(errors, {'queued': {'code': 'SERVER_RESTARTED'}, 'processing': {'code': 'SERVER_RESTARTED'},
                                  'completed': None})

    def test_accept_repeat_full_queue_and_failure(self):
        service = self.service(capacity=1)
        accepted, reused = service.submit(payload('one'))
        self.assertFalse(reused)
        self.assertTrue(self.engine.entered.wait(5))
        with self.assertRaises(ApiError) as full:
            service.submit(payload('two'))
        self.assertEqual((full.exception.status, full.exception.message), (503, self.store.busy_message))
        again, reused = service.submit(payload('one'))
        self.assertEqual((again['sequence_id'], reused), (accepted['sequence_id'], True))
        self.engine.release.set()
        self.assertEqual(wait_finished(service, accepted['sequence_id'])['status'], 'completed')
        failed, _ = service.submit(payload('bad', fail=True))
        self.assertEqual(wait_finished(service, failed['sequence_id'])['error'], {'code': 'INFERENCE_FAILED'})

    def test_result_that_cannot_be_saved_is_not_an_inference_failure(self):
        self.engine.release.set()
        service, update = self.service(), self.store.update

        def broken(sequence_id, status, **values):
            if status == 'completed':
                raise storage_unavailable()
            update(sequence_id, status, **values)
        self.store.update = broken
        accepted, _ = service.submit(payload('one'))
        self.assertEqual(wait_finished(service, accepted['sequence_id'])['error'], {'code': 'STORAGE_UNAVAILABLE'})

    def test_closed_service_refuses_new_jobs_but_answers_repeats(self):
        self.engine.release.set()
        service = self.service()
        accepted, _ = service.submit(payload('one'))
        wait_finished(service, accepted['sequence_id'])
        service.closed = True
        self.assertTrue(service.submit(payload('one'))[1])
        with self.assertRaises(ApiError):
            service.submit(payload('two'))


class SqliteStore(StoreRules, unittest.TestCase):
    def open_store(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'data' / 'jobs.sqlite3'
        return SqliteJobStore(self.path)

    def test_a_job_can_be_read_after_reopening_the_file(self):
        row = new_row(job_request())
        self.store.insert(row)
        self.assertEqual(SqliteJobStore(self.path).find(row['_id']), row)


@needs('pymongo')
class MongoStore(StoreRules, unittest.TestCase):
    def open_store(self):
        opened = opened_client()
        client, database = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        return MongoJobStore(client, database)

    def test_duplicate_key_is_reported_without_storage_details(self):
        self.store.insert(new_row(job_request('same')))
        with self.assertRaises(DuplicateRequest):
            self.store.insert(new_row(job_request('same')))

    def test_job_saved_by_another_server_is_returned(self):
        """확인과 저장 사이에 같은 키가 저장되면 새 작업 대신 그 작업을 돌려줍니다."""
        saved = new_row(JobRequest('same', {}, request_fingerprint({})))
        self.store.insert(saved)
        service, find_key, calls = self.service(capacity=1), self.store.find_key, []

        def late(key):
            calls.append(key)
            return None if len(calls) == 1 else find_key(key)
        self.store.find_key = late
        found, reused = service.submit(payload('same'))
        self.assertEqual((found['sequence_id'], reused), (saved['_id'], True))
        self.assertTrue(service.slots.acquire(blocking=False))

    def test_deleted_job_is_not_reported_as_saved(self):
        with self.assertRaises(RuntimeError):
            self.store.update('none', 'completed', result={})

    def test_storage_failure_hides_the_address(self):
        from pymongo.errors import ServerSelectionTimeoutError

        def broken(query):
            raise ServerSelectionTimeoutError('mongodb://user:password@host')
        self.store.collection = type('Broken', (), {'find_one': staticmethod(broken)})
        with self.assertRaises(ApiError) as caught:
            self.store.find('any')
        self.assertEqual((caught.exception.status, caught.exception.code), (503, 'STORAGE_UNAVAILABLE'))
        self.assertNotIn('password', caught.exception.message)


class HttpAnswers(unittest.TestCase):
    """접수 서버의 상태 번호와 오류 코드입니다."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        predictor = ControlledPredictor()
        predictor.model_hash = 'hash'
        predictor.release.set()
        cls.service = LocalJobService(SqliteJobStore(Path(cls.folder.name) / 'jobs.sqlite3'), predictor, ANY_INPUT)
        cls.server = JobServer(0, cls.service)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.service.close()
        cls.folder.cleanup()

    def ask(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=10)
        try:
            connection.request(method, path, body, headers)
            answer = connection.getresponse()
            return answer.status, json.loads(answer.read())
        finally:
            connection.close()

    def code(self, *request, **headers):
        status, answer = self.ask(*request, **headers)
        return status, answer['error']['code']

    def test_health(self):
        self.assertEqual(self.ask('GET', '/health'), (200, {
            'status': 'ready', 'storage': 'sqlite', 'model_sha256': 'hash', 'local_only': True}))

    def test_first_request_is_202_and_repeat_is_200(self):
        body = json.dumps(payload('http')).encode()
        status, first = self.ask('POST', '/jobs', body)
        self.assertEqual((status, first['reused']), (202, False))
        status, again = self.ask('POST', '/jobs', body)
        self.assertEqual((status, again['reused'], again['sequence_id']), (200, True, first['sequence_id']))
        wait_finished(self.service, first['sequence_id'])
        self.assertEqual(self.ask('GET', f"/jobs/{first['sequence_id']}")[1]['status'], 'completed')

    def test_unknown_paths_and_jobs(self):
        self.assertEqual(self.code('GET', '/none'), (404, 'NOT_FOUND'))
        self.assertEqual(self.code('POST', '/none', b'{}'), (404, 'NOT_FOUND'))
        self.assertEqual(self.code('GET', '/jobs/1'), (404, 'JOB_NOT_FOUND'))
        self.assertEqual(self.code('GET', '/jobs/' + '0' * 36), (404, 'JOB_NOT_FOUND'))

    def test_bad_bodies(self):
        self.assertEqual(self.code('POST', '/jobs', b''), (413, 'BODY_SIZE'))
        self.assertEqual(self.code('POST', '/jobs', **{'Content-Length': '1000001'}), (413, 'BODY_SIZE'))
        self.assertEqual(self.code('POST', '/jobs', **{'Content-Length': 'x'}), (400, 'INVALID_LENGTH'))
        self.assertEqual(self.code('POST', '/jobs', **{'Transfer-Encoding': 'chunked'}), (400, 'UNSUPPORTED_ENCODING'))
        for body in (b'{', b'{"input": NaN}', b'\xff'):
            with self.subTest(body=body):
                self.assertEqual(self.code('POST', '/jobs', body), (422, 'INVALID_JSON'))

    def test_unexpected_error_does_not_leak_details(self):
        broken = self.service.check_storage
        self.service.check_storage = lambda: 1 / 0
        try:
            status, answer = self.ask('GET', '/health')
        finally:
            self.service.check_storage = broken
        self.assertEqual((status, answer['error']['code']), (500, 'INTERNAL_ERROR'))
        self.assertNotIn('division', json.dumps(answer))


class SecondServer(unittest.TestCase):
    """같은 포트로 서버를 실수로 한 번 더 켠 경우입니다. 먼저 켠 서버의 작업은 그대로여야 합니다."""

    def test_running_job_is_not_marked_as_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            path, predictor = Path(folder) / 'jobs.sqlite3', ControlledPredictor()
            service = LocalJobService(SqliteJobStore(path), predictor, ANY_INPUT)
            server = JobServer(0, service)
            try:
                job, _ = service.submit(payload('running'))
                self.assertTrue(predictor.entered.wait(5))
                with self.assertRaises(OSError):
                    self.start_again(server.server_port, path)
                self.assertEqual(service.get(job['sequence_id'])['status'], 'processing')
            finally:
                predictor.release.set()
                server.server_close()
                service.close()

    def start_again(self, port, path):
        """실제 명령을 모델 없이 실행합니다. 포트가 열리면 기다리지 않고 바로 끝냅니다."""
        command = EXPERIMENTS / '02_파이프라인/job_api_v0.1_20261106/serve_job_api.py'
        options = [command.name, '--port', str(port), '--db', str(path)]
        with mock.patch('sys.argv', options), mock.patch('ksl.models.predictor.SignFeaturePredictor'), \
                mock.patch('ksl.serving.job_server.serve_until_stopped',
                           lambda server, close: (server.server_close(), close())), mock.patch('builtins.print'):
            runpy.run_path(str(command), run_name='__main__')


if __name__ == '__main__':
    unittest.main()
