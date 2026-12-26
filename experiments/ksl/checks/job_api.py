"""작업 접수 API에 정상·중복·잘못된 요청을 보내고, 직접 추론한 결과와 같은지 확인합니다."""
import time
import uuid

from ..common.files import read_json, write_json
from ..common.folders import new_run_folder
from ..common.http import send_json
from ..jobs.records import FINISHED
from .progress import client_key, copied, expect

SCOPE = '로컬 고정 특징 요청의 서버 연결 검사. 정확도 평가·모바일·AWS 검증이 아님.'


class JobApi:
    """서버 주소 하나에 작업을 접수하고 조회합니다."""

    def __init__(self, port):
        self.base_url = f'http://127.0.0.1:{port}'

    def health(self):
        return send_json(self.base_url + '/health')

    def submit(self, payload):
        return send_json(self.base_url + '/jobs', payload)

    def get(self, sequence_id):
        return send_json(f'{self.base_url}/jobs/{sequence_id}')

    def finished(self, sequence_id, seconds, interval):
        """작업이 끝나면 돌려줍니다. 시간 안에 끝나지 않으면 마지막 상태입니다."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            status, row = self.get(sequence_id)
            expect(status == 200)
            if row['status'] in FINISHED:
                break
            time.sleep(interval)
        return row


class JobApiCheck:
    """검사를 순서대로 실행하며 통과한 항목을 모읍니다."""

    def __init__(self, api, engine, source):
        self.api = api
        self.engine = engine
        self.payload = {'client_request_id': client_key('check'), 'input': source}
        self.checks = []

    def _passed(self, name):
        self.checks.append({'name': name, 'pass': True})

    def run(self):
        """(접수 응답, 완료한 작업)을 돌려줍니다."""
        expected = self.engine.predict(self.payload['input'])
        status, health = self.api.health()
        expect(status == 200 and health['model_sha256'] == self.engine.model_hash)
        self._passed('모델 버전 일치')
        status, accepted = self.api.submit(self.payload)
        expect(status == 202)
        self._passed('접수 202 및 작업 ID')
        completed = self._completed(accepted['sequence_id'], expected)
        self._repeated(accepted['sequence_id'])
        self._refused()
        return accepted, completed

    def _completed(self, sequence_id, expected):
        completed = self.api.finished(sequence_id, seconds=30, interval=.1)
        expect(completed['status'] == 'completed', completed)
        expect(completed['result']['candidate'] == expected['candidate'])
        expect(completed['result']['model']['sha256'] == expected['model']['sha256'])
        self._passed('기존 직접 추론과 결과 일치')
        return completed

    def _repeated(self, sequence_id):
        status, reused = self.api.submit(self.payload)
        expect(status == 200 and reused['reused'] and reused['sequence_id'] == sequence_id)
        self._passed('동일 요청 재전송 시 같은 ID')

    def _refused(self):
        changed = copied(self.payload)
        changed['input']['request_id'] = 'different-input'
        expect(self.api.submit(changed)[0] == 409)
        self._passed('같은 키·다른 입력 409')
        short = copied(self.payload)
        short['client_request_id'] = client_key('bad')
        short['input']['features'] = short['input']['features'][:29]
        expect(self.api.submit(short)[0] == 422)
        self._passed('잘못된 프레임 수 422')
        expect(self.api.get(uuid.uuid4())[0] == 404)
        self._passed('없는 작업 404')


def check_job_api(port, engine, request_path, results):
    """검사 기록을 results 아래 새 폴더에 저장하고 (기록, 경로)를 돌려줍니다."""
    check = JobApiCheck(JobApi(port), engine, read_json(request_path))
    accepted, completed = check.run()
    record = {'checks': check.checks, 'accepted': accepted, 'completed': completed,
              'model_sha256': engine.model_hash, 'scope': SCOPE}
    output = new_run_folder(results) / 'job_api_check.json'
    write_json(output, record)
    return record, output


def print_report(record, output):
    print('\n=== 비동기 작업 API 검사 완료 ===')
    for check in record['checks']:
        print('[PASS]', check['name'])
    print('단어 후보:', record['completed']['result']['candidate']['display_name'])
    print('작업 ID:', record['accepted']['sequence_id'])
    print('검사 기록:', output)
