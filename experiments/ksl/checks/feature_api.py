"""특징 API의 상태, 정상 추론, 잘못된 입력 거부를 확인합니다."""
import copy
from urllib.error import URLError
from urllib.parse import urlparse

from ..common.files import read_json, write_json
from ..common.folders import KSL_DATA, latest, new_run_folder
from ..common.http import send_json

RESULT_FOLDER = KSL_DATA / 'http_api_checks'
PREDICT = '/v1/experimental/predict'
SCOPE = '노트북 내부 HTTP 호출 검증. 앱 연동·외부 배포·새 정확도 평가가 아님.'


def latest_request():
    paths = (KSL_DATA / 'feature_inference_runs').glob('*/request.json')
    return latest(paths, '먼저 특징 JSON 추론 예제를 실행하세요.').resolve()


def require_local(base_url):
    url = urlparse(base_url)
    if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost'):
        raise ValueError('이 검사는 노트북 내부127.0.0.1 또는 localhost 주소에만 사용하세요.')


class FeatureApiCheck:
    """서버 주소 하나에 요청을 차례로 보내며 통과한 검사를 모읍니다."""

    def __init__(self, base_url):
        require_local(base_url)
        self.base_url = base_url
        self.checks = []

    def _exchange(self, route, payload=None):
        try:
            return send_json(self.base_url.rstrip('/') + route, payload, 'application/json; charset=utf-8')
        except URLError as error:
            raise RuntimeError('API에 연결하지 못했습니다. 다른 터미널에서 서버를 먼저 실행하고 켜두세요.') from error

    def _passed(self, name, status):
        self.checks.append({'check': name, 'http_status': status, 'passed': True})

    def health(self):
        status, health = self._exchange('/health')
        if status != 200 or health.get('status') != 'ready':
            raise RuntimeError('서버의 모델 준비 상태 검사 실패')
        self._passed('모델 준비 상태', status)
        return health

    def normal(self, request, health, reference):
        """정상 요청의 결과가 파일로 저장한 직접 호출 결과와 같은지 봅니다."""
        status, result = self._exchange(PREDICT, request)
        if status != 200 or result.get('request_id') != request['request_id'] \
                or result.get('model', {}).get('sha256') != health['model_sha256']:
            raise RuntimeError('정상 요청의 응답·요청 ID·모델 해시 검사 실패')
        if reference.is_file():
            expected = read_json(reference)
            if expected['model']['sha256'] != result['model']['sha256']:
                raise RuntimeError('예제 생성 시점과 API 모델이 다릅니다. 모델 경로를 확인하세요.')
            if expected['candidate'] != result['candidate']:
                raise RuntimeError('직접 호출과 HTTP 호출의 후보가 다릅니다.')
        self._passed('정상 특징 추론·직접 호출 결과 대응', status)
        return result

    def short_request(self, request):
        """한 프레임이 모자란 요청을 거부하는지 봅니다."""
        invalid = copy.deepcopy(request)
        invalid['features'] = invalid['features'][:29]
        status, result = self._exchange(PREDICT, invalid)
        if status != 422 or result.get('detail', {}).get('code') != 'INVALID_FEATURE_INPUT':
            raise RuntimeError('잘못된29프레임 요청 거부 검사 실패')
        self._passed('잘못된 프레임 수 거부', status)
        return result


def check_feature_api(base_url, request_path=None):
    """검사를 모두 실행하고 (검사 목록, 정상 응답, 기록 경로)를 돌려줍니다."""
    check = FeatureApiCheck(base_url)
    path = request_path.resolve() if request_path else latest_request()
    request = read_json(path)
    health = check.health()
    result = check.normal(request, health, path.with_name('response.json'))
    invalid = check.short_request(request)
    report = {'base_url': base_url, 'request_file': str(path), 'checks': check.checks, 'health': health,
              'normal_response': result, 'invalid_response': invalid, 'scope': SCOPE}
    output = new_run_folder(RESULT_FOLDER) / 'http_check.json'
    write_json(output, report)
    if read_json(output) != report:
        raise RuntimeError('검사 기록 저장 후 재읽기 실패')
    return check.checks, result, output
