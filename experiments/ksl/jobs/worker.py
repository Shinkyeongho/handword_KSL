"""요청 이벤트를 하나씩 읽어 추론하고 결과를 저장하는 워커입니다.

단일 파티션·단일 워커가 기준입니다. 결과를 저장한 뒤에만 읽은 위치를 확정하므로, 도중에 종료되면
같은 요청을 다시 읽습니다.
"""
import threading
import uuid

from ..common.names import topics
from .errors import ProcessingError
from .events import read_request
from .queued_service import JOBS
from .records import ACTIVE, FINISHED, now

CONSUMER_SETTINGS = {'enable_auto_commit': False, 'auto_offset_reset': 'earliest', 'max_poll_records': 1,
                     'max_poll_interval_ms': 300000, 'request_timeout_ms': 30000}


def request_consumer(broker, prefix):
    from kafka import KafkaConsumer
    return KafkaConsumer(topics(prefix)['requested'], bootstrap_servers=broker, group_id=prefix + '.worker.v1',
                         **CONSUMER_SETTINGS)


class FeatureWorker:
    """특징 요청을 처리합니다. 영상 워커는 아래 문구와 실패 코드만 바꿉니다."""

    failure_code = 'INFERENCE_FAILED'
    missing_job = '작업 문서 없음'
    wrong_event = '이벤트 ID 불일치'

    def __init__(self, client, predictor, consumer, database):
        self.client = client
        self.predictor = predictor
        self.consumer = consumer
        self.jobs = client[database][JOBS]
        self.rejected = client[database]['rejected_events']
        self.stop_event = threading.Event()

    def report(self, sequence_id, error):
        print(f"처리 완료: {sequence_id} / {'failed' if error else 'completed'}", flush=True)

    def handle(self, message):
        """이벤트 하나를 처리합니다. 돌아온 뒤에 읽은 위치를 확정합니다."""
        try:
            event = read_request(message.value)
            row = self._job_of(event)
        except (ValueError, KeyError, TypeError) as error:
            self._reject(message, error)
            return
        if row['status'] in FINISHED:
            return
        token = str(uuid.uuid4())
        row = self._claim(row['_id'], token, message)
        if row is None:
            return
        result, error = self._predict(row, event)
        self._finish(row['_id'], token, result, error)
        self.report(row['_id'], error)

    def _job_of(self, event):
        row = self.jobs.find_one({'_id': event['sequence_id']})
        if row is None:
            raise ValueError(self.missing_job)
        if event.get('event_id') != row['outbox']['request']['event_id']:
            raise ValueError(self.wrong_event)
        return row

    def _reject(self, message, error):
        """잘못된 이벤트를 조용히 버리지 않고, Kafka 위치를 이름으로 삼아 이유를 남깁니다."""
        self.rejected.update_one({'_id': f'{message.topic}:{message.partition}:{message.offset}'},
                                 {'$setOnInsert': {'reason': str(error), 'created_at': now()}}, upsert=True)

    def _claim(self, sequence_id, token, message):
        """이 워커가 처리한다고 표시합니다. 그 사이 끝난 작업이면 None입니다."""
        from pymongo import ReturnDocument
        place = {'topic': message.topic, 'partition': message.partition, 'offset': message.offset}
        return self.jobs.find_one_and_update(
            {'_id': sequence_id, 'status': {'$in': list(ACTIVE)}},
            {'$set': {'status': 'processing', 'updated_at': now(), 'run_token': token, 'consumed': place},
             '$inc': {'attempts': 1}}, return_document=ReturnDocument.AFTER)

    def _predict(self, row, event):
        """(결과, 오류 코드) 중 하나만 채워 돌려줍니다."""
        try:
            if any(value != self.predictor.model_hash for value in (row['model_sha256'], event.get('model_sha256'))):
                raise ProcessingError('MODEL_VERSION_MISMATCH')
            return self.predictor.predict(row['input']), None
        except ProcessingError as error:
            return None, error.code
        except Exception:
            return None, self.failure_code

    def _finish(self, sequence_id, token, result, error):
        """결과와 '보낼 이벤트'를 함께 저장합니다. 다른 워커가 가져갔으면 확정하지 않고 멈춥니다."""
        changed = self.jobs.update_one(
            {'_id': sequence_id, 'run_token': token, 'status': 'processing'},
            {'$set': {'status': 'failed' if error else 'completed', 'result': result, 'error_code': error,
                      'updated_at': now(), 'outbox.result': {'event_id': str(uuid.uuid4()), 'published': False}}})
        if changed.matched_count != 1:
            raise RuntimeError('작업 소유권이 변경되어 커밋하지 않습니다.')

    def run(self):
        """Ctrl+C를 누를 때까지 처리합니다. 저장이나 확정에 실패하면 멈추고, 다시 켜면 그 요청부터 읽습니다."""
        try:
            while not self.stop_event.is_set():
                for batch in self.consumer.poll(timeout_ms=500, max_records=1).values():
                    for message in batch:
                        self.handle(message)
                        self.consumer.commit()
        except KeyboardInterrupt:
            pass
        finally:
            self.consumer.close(autocommit=False)
            self.client.close()


class VideoWorker(FeatureWorker):
    """영상 요청을 처리합니다."""

    failure_code = 'VIDEO_PROCESSING_FAILED'
    missing_job = wrong_event = '작업·이벤트 ID 불일치'

    def report(self, sequence_id, error):
        print('영상 작업 완료:', sequence_id, '/', error or 'completed', flush=True)
