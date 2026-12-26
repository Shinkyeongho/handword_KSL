"""접수한 작업이 Kafka를 거쳐 워커, MongoDB, 완료 이벤트까지 이어졌는지 확인합니다."""
import json
import time

from ..common.files import read_json
from ..common.folders import new_run_folder
from ..common.kafka import read_event
from ..common.mongo import connect
from ..common.names import topics
from ..jobs.queued_service import JOBS
from ..jobs.records import FINISHED
from .job_api import JobApi, check_job_api, print_report
from .mongo_jobs import latest_report
from .progress import client_key, expect, finish

SCOPE = '고정 특징 요청의 통합 검사. 정확도 평가·Spark·알림·AWS 검증이 아님.'
OFFLINE_CHECKS = 6


class KafkaJobCheck:
    """검사할 API, DB, 토픽을 정합니다. 결과는 results 폴더에 저장합니다."""

    def __init__(self, port, database, prefix, broker, results):
        self.port = port
        self.api = JobApi(port)
        self.database = database
        self.topics = topics(prefix)
        self.prefix = prefix
        self.broker = broker
        self.results = results
        self.pending = results / 'pending_probe.json'

    def queue_only(self, request_path):
        """워커를 끈 채 접수해, 작업이 대기 상태로 남는지 봅니다."""
        payload = {'client_request_id': client_key('offline'), 'input': read_json(request_path)}
        status, row = self.api.submit(payload)
        expect(status == 202)
        for _ in range(OFFLINE_CHECKS):
            time.sleep(.5)
            status, current = self.api.get(row['sequence_id'])
            expect(status == 200 and current['status'] == 'queued', '워커를 먼저 종료했는지 확인하세요.')
        self.pending.parent.mkdir(exist_ok=True)
        saved = {'sequence_id': row['sequence_id'], 'database': self.database, 'prefix': self.prefix}
        self.pending.write_text(json.dumps(saved), encoding='utf-8')

    def finish_pending(self):
        """워커를 다시 켠 뒤, 남아 있던 작업이 완료되는지 봅니다."""
        saved = read_json(self.pending)
        expect(saved['database'] == self.database and saved['prefix'] == self.prefix)
        row = self.api.finished(saved['sequence_id'], seconds=60, interval=.25)
        expect(row['status'] in FINISHED, '처리 시간 초과: Kafka·API·워커 로그를 확인하세요.')
        expect(row['status'] == 'completed', row)
        return self._trace(row, new_run_folder(self.results), '워커 중지 후 재개')

    def full_path(self, engine, request_path):
        """새 작업을 접수해 완료 이벤트까지 봅니다."""
        print_report(*check_job_api(self.port, engine, request_path, self.results))
        latest = latest_report(self.results)
        return self._trace(read_json(latest)['completed'], latest.parent, '정상 전체 경로')

    def _trace(self, row, output, mode):
        saved = self._published(row)
        event = self._event(row, saved['outbox']['result'])
        print('[PASS] Kafka 완료 이벤트와 예측 단어 일치')
        return finish(output, 'kafka_pipeline_check.json', {
            'sequence_id': row['sequence_id'], 'candidate': row['result']['candidate'], 'database': self.database,
            'prefix': self.prefix, 'request_consumed': saved['consumed'], 'attempts': saved['attempts'],
            'outbox': saved['outbox'], 'completed_event': event, 'mode': mode, 'scope': SCOPE})

    def _published(self, row):
        """완료 이벤트까지 발행된 작업 문서를 찾아 API 결과와 비교합니다."""
        with connect() as client:
            jobs, deadline = client[self.database][JOBS], time.monotonic() + 40
            while time.monotonic() < deadline:
                saved = jobs.find_one({'_id': row['sequence_id']})
                if saved and saved.get('outbox', {}).get('result', {}).get('published'):
                    break
                time.sleep(.25)
        expect(saved and saved['status'] == 'completed' and saved['result'] == row['result'])
        expect(saved['consumed']['topic'] == self.topics['requested'] and saved['attempts'] >= 1)
        print('[PASS] Kafka 요청 소비 위치·MongoDB 결과 확인')
        expect(saved['outbox']['request']['published'] and saved['outbox']['result']['published'])
        print('[PASS] 요청·완료 Outbox 발행 확인')
        return saved

    def _event(self, row, place):
        event = read_event(self.broker, self.topics['completed'], place['partition'], place['offset'],
                           lambda value: value['event_id'] == place['event_id'])
        expect(event and event['sequence_id'] == row['sequence_id'])
        expect(event['candidate'] == row['result']['candidate'])
        return event
