"""새 인식 요청 하나가 Spark 통계에 한 번만 반영되는지 확인합니다."""
from ..common.files import read_json
from ..common.folders import new_run_folder
from ..common.mongo import connect
from ..common.names import LOCAL_BROKER
from ..jobs.pipelines import FEATURE_PREFIX
from .job_api import JobApi
from .progress import client_key, expect, finish, until
from .stats import DUPLICATES, minute_of, resend_completed, wait_read, word_counts

DATABASE = 'ksl_demo_stream_stats_v1'
SECONDS = 120
TIMEOUT = '집계 확인 시간 초과. Spark·API·워커·Kafka·MongoDB 로그를 확인하세요.'
SCOPE = '고정 특징 입력의 통계 반영·중복 방지 검사. 모델 정확도나 지연 목표 평가가 아님.'


def _recognized(api, request_path):
    status, job = api.submit({'client_request_id': client_key('spark-check'), 'input': read_json(request_path)})
    expect(status == 202)

    def completed():
        _, value = api.get(job['sequence_id'])
        if value['status'] == 'failed':
            raise RuntimeError('인식 작업 실패: ' + str(value['error']))
        return value if value['status'] == 'completed' else None
    return until(completed, SECONDS, message=TIMEOUT)


def check_job_stats(port, request_path, results):
    """검사 기록의 경로를 돌려줍니다."""
    job = _recognized(JobApi(port), request_path)
    candidate = job['result']['candidate']
    print('[PASS] 새 인식 작업 완료: ' + candidate['display_name'], flush=True)
    with connect() as client:
        before, after = _counted_once(client[DATABASE], job['sequence_id'], candidate)
    return finish(new_run_folder(results), 'spark_stats_check.json', {
        'sequence_id': job['sequence_id'], 'candidate': candidate, 'stats_before': before, 'stats_after': after,
        'duplicate_events_sent': DUPLICATES, 'passed': 4, 'scope': SCOPE})


def _counted_once(database, sequence_id, candidate):
    row = until(lambda: database.event_ledger.find_one({'sequence_id': sequence_id}), SECONDS, message=TIMEOUT)
    expect(row['event']['candidate'] == candidate)
    print('[PASS] Kafka 완료 이벤트의 Spark 원장 반영', flush=True)

    def counts():
        found = word_counts(database, candidate['class_id'], minute_of(row))
        return {'total': found[0], 'window': found[1]} if found else None
    before = until(counts, SECONDS, message=TIMEOUT)
    print('[PASS] 단어별 누적·1분 집계와 고유 원장 건수 일치', flush=True)
    wait_read(database, resend_completed(LOCAL_BROKER, FEATURE_PREFIX, row), SECONDS, TIMEOUT)
    after = counts()
    expect(after == before, '검사 중 다른 요청이 들어왔는지 또는 중복 집계 여부를 확인하세요.')
    expect(database.event_ledger.count_documents({'_id': row['_id']}) == 1)
    print('[PASS] 동일 완료 이벤트 3회 재전달 후 통계 유지', flush=True)
    return before, after
