"""커피 영상의 완료 이벤트가 Spark 통계에 한 번만 반영되는지 확인합니다."""
from ..common.folders import new_run_folder
from ..common.mongo import connect
from ..common.names import topics
from .progress import Checks, expect, finish, until
from .stats import DUPLICATES, minute_of, resend_completed, wait_read, word_counts
from .video_api import VideoApi, job_payload

SECONDS = 180
TIMEOUT = '확인 시간 초과. API·영상 워커·Spark·Kafka·MongoDB 로그를 확인하세요.'
SCOPE = '기존 커피 영상 재사용의 통계 경로·중복 방지 검사. 새로운 정확도·지연 목표 평가는 아님.'


class VideoStatsCheck:
    """검사할 API, 통계 DB, 토픽을 정합니다."""

    def __init__(self, port, stats_database, prefix, broker):
        self.api = VideoApi(port)
        self.stats_database = stats_database
        self.prefix = prefix
        self.broker = broker
        self.checks = Checks()

    def run(self, video, results):
        """검사 기록의 경로를 돌려줍니다."""
        status, health = self.api.health()
        expect(status == 200 and health['topics']['completed'] == topics(self.prefix)['completed'])
        file_id, job = self._recognized(video)
        with connect() as client:
            before, after, place = self._counted_once(client[self.stats_database], job)
        return finish(new_run_folder(results), 'video_spark_check.json', {
            'passed': len(self.checks), 'checks': self.checks.names, 'sequence_id': job['sequence_id'],
            'file_id': file_id, 'candidate': job['result']['candidate'], 'stats_database': self.stats_database,
            'prefix': self.prefix, 'stats_before': before, 'stats_after': after,
            'duplicate_events_sent': DUPLICATES, 'last_duplicate_offset': place, 'scope': SCOPE})

    def _recognized(self, video):
        status, uploaded = self.api.upload(video.read_bytes())
        expect(status == 201)
        status, job = self.api.submit(job_payload('video-spark', uploaded['file_id']))
        expect(status == 202)

        def completed():
            status, value = self.api.job(job['sequence_id'])
            expect(status == 200)
            if value['status'] == 'failed':
                raise RuntimeError('영상 처리 실패: ' + str(value['error']))
            return value if value['status'] == 'completed' else None
        final = until(completed, SECONDS, message=TIMEOUT)
        expect(final['result']['candidate']['class_id'] == 'coffee')
        self.checks.passed('새 커피 영상 업로드·워커 처리 완료')
        return uploaded['file_id'], final

    def _counted_once(self, database, job):
        """(다시 보내기 전 건수, 보낸 뒤 건수, 마지막으로 보낸 위치)를 돌려줍니다."""
        ledger, where = database.event_ledger, {'sequence_id': job['sequence_id']}
        row = until(lambda: ledger.find_one(where), SECONDS, message=TIMEOUT)
        expect(row['event']['candidate'] == job['result']['candidate'])
        expect(row['source']['topic'] == topics(self.prefix)['completed'])
        self.checks.passed('영상 완료 이벤트의 Spark 원장 반영')

        def counts():
            found = word_counts(database, 'coffee', minute_of(row))
            return dict(zip(('coffee_total', 'coffee_window', 'completed_total'), found)) if found else None
        before = until(counts, SECONDS, message=TIMEOUT)
        self.checks.passed('단어별 누적·1분·완료 건수와 고유 원장 일치')
        place = resend_completed(self.broker, self.prefix, row)
        wait_read(database, place, SECONDS, TIMEOUT)
        after = counts()
        expect(after == before, '검사 중 다른 요청이 들어왔는지 또는 중복 집계 여부를 확인하세요.')
        expect(ledger.count_documents(where) == 1)
        expect(ledger.find_one({'_id': row['_id']})['event_time'] == row['event_time'])
        self.checks.passed('동일 완료 이벤트 3회 재전달 후 건수·원장 시각 유지')
        return before, after, place
