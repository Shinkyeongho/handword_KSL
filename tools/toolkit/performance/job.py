"""영상 작업 하나를 처리한 시험의 보고서입니다."""
from collections import Counter

from .values import timestamp_span_seconds

# 보고서에 있어야 하는 거부 시험과 HTTP 상태입니다.
EXPECTED_REJECTIONS = {
    '같은 요청 키·다른 구간 거부 HTTP 409': '409',
    '잘못된 프레임 구간 거부 HTTP 422': '422',
    '없는 영상 파일 ID 거부 HTTP 404': '404',
    '없는 작업 조회 HTTP 404': '404',
}


def _check_scenario(report):
    if report.get('passed') != len(report.get('checks', [])):
        raise ValueError('Passed check count mismatch')
    if report['job_result']['status'] != 'completed':
        raise ValueError('Completed job required')
    if not all(case in report['checks'] for case in EXPECTED_REJECTIONS):
        raise ValueError('Expected rejection scenario checks missing')


def _duration(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value < float('inf'):
        raise ValueError('Invalid feature duration')
    return value


def audit_job(report):
    _check_scenario(report)
    job = report['job_result']
    latency = _duration(job['result']['feature_inference_ms'])
    return {
        'scope': 'one saved coffee-video job; not mobile or ingestion-to-ledger latency',
        'samples': 1,
        'created_to_completed_state_seconds': timestamp_span_seconds(job['created_at'], job['updated_at']),
        'feature_inference_ms': latency,
        'expected_rejection_test_cases': dict(Counter(EXPECTED_REJECTIONS.values())),
        'expected_rejection_case_count': len(EXPECTED_REJECTIONS),
        'production_error_rate': None,
    }
