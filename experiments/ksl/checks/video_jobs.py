"""영상 하나를 올려 작업을 접수하고, 워커의 결과와 Kafka 이벤트까지 확인합니다."""
import uuid

from ..common.folders import new_run_folder
from ..common.kafka import read_event
from ..common.mongo import connect
from ..common.names import topics
from ..jobs.queued_service import JOBS
from ..jobs.records import FINISHED
from .progress import Checks, expect, finish, until
from .video_api import VideoApi, job_payload, sha256_bytes
from .video_reference import COFFEE_LAST_FRAME, same_shapes

WHOLE = {'start': 1, 'end': COFFEE_LAST_FRAME}
SCOPE = '로컬 단일 워커의 커피 회귀 검사. 모바일·Spark 통계·새 정확도 평가는 아님.'


class VideoJobCheck:
    """검사할 API, DB, 토픽을 정합니다."""

    def __init__(self, port, database, prefix, broker):
        self.api = VideoApi(port)
        self.database = database
        self.topics = topics(prefix)
        self.broker = broker
        self.checks = Checks()

    def run(self, video, results):
        """(작업 ID, 기록 경로)를 돌려줍니다."""
        status, health = self.api.health()
        expect(status == 200)
        expect(health['database'] == self.database)
        self.checks.passed('영상 작업 API·MongoDB 준비')
        data = video.read_bytes()
        digest = sha256_bytes(data)
        status, uploaded = self.api.upload(data)
        expect(status == 201 and uploaded['sha256'] == digest)
        self.checks.passed('영상 업로드 HTTP 201·원본 해시 일치')
        sequence_id = self._accepted(job_payload('coffee', uploaded['file_id']))
        final = self._finished(sequence_id, digest)
        event = self._published(final)
        output = finish(new_run_folder(results), 'video_job_check.json', {
            'passed': len(self.checks), 'checks': self.checks.names, 'file_id': uploaded['file_id'],
            'sequence_id': sequence_id, 'upload': uploaded, 'job_result': final, 'completed_event': event,
            'scope': SCOPE})
        return sequence_id, output

    def _accepted(self, payload):
        """정상 접수, 다시 보낸 요청, 거부할 요청을 차례로 확인하고 작업 ID를 돌려줍니다."""
        status, job = self.api.submit(payload)
        expect(status == 202)
        sequence_id = job['sequence_id']
        self.checks.passed('영상 인식 작업 접수 HTTP 202·작업 ID')
        status, reused = self.api.submit(payload)
        expect(status == 200 and reused['reused'] and reused['sequence_id'] == sequence_id)
        self.checks.passed('같은 요청 재전송 시 같은 작업 ID HTTP 200')
        end = WHOLE['end']
        for name, status, change in (
                ('같은 요청 키·다른 구간 거부 HTTP 409', 409, {'frame_interval': {'start': 2, 'end': end}}),
                ('잘못된 프레임 구간 거부 HTTP 422', 422, {'frame_interval': {'start': 0, 'end': end}}),
                ('없는 영상 파일 ID 거부 HTTP 404', 404, {'file_id': str(uuid.uuid4())})):
            expect(self.api.submit({**payload, **change})[0] == status)
            self.checks.passed(name)
        expect(self.api.job(str(uuid.uuid4()))[0] == 404)
        self.checks.passed('없는 작업 조회 HTTP 404')
        return sequence_id

    def _finished(self, sequence_id, digest):
        def finished():
            status, value = self.api.job(sequence_id)
            expect(status == 200)
            return value if value['status'] in FINISHED else None
        final = until(finished, 180, message='180초 안에 처리되지 않았습니다. 워커·Kafka 로그를 확인하세요.')
        expect(final['status'] == 'completed', final)
        expect(final['result']['candidate']['class_id'] == 'coffee', final['result'])
        processing = final['result']['video_processing']
        expect(processing['video_sha256'] == digest and processing['frame_interval'] == WHOLE)
        expect(same_shapes(processing))
        self.checks.passed('워커 영상 처리·커피 후보·구간·특징 크기 확인')
        return final

    def _published(self, final):
        with connect() as client:
            jobs = client[self.database][JOBS]

            def published():
                row = jobs.find_one({'_id': final['sequence_id']})
                sent = row.get('outbox', {})
                return row if all(sent.get(kind, {}).get('published') for kind in ('request', 'result')) else None
            row = until(published, 30, .2, 'Outbox Kafka 발행 확인 시간 초과')
        expect(row['result'] == final['result'] and row['consumed']['topic'] == self.topics['requested'])
        self.checks.passed('Kafka 요청 소비 위치·MongoDB 결과 일치')
        self.checks.passed('요청·완료 Outbox 발행 확인')
        place = row['outbox']['result']
        event = read_event(self.broker, self.topics['completed'], place['partition'], place['offset'],
                           lambda value: value.get('event_id') == place['event_id'])
        expect(event and event['sequence_id'] == final['sequence_id'])
        expect(event['candidate'] == final['result']['candidate'])
        self.checks.passed('실제 Kafka 완료 이벤트·API 결과 일치')
        return event
