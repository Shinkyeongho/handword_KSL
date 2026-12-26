"""업로드한 영상이 그대로 저장되는지, 저장본으로 같은 특징이 나오는지, 잘못된 파일을 거부하는지 확인합니다."""
import http.client
import uuid

from ..common.arrays import load_arrays
from ..common.files import read_json
from ..common.folders import new_run_folder
from ..jobs.video_predictor import PIPELINE_COMMAND
from ..predictions.pipeline import VideoFeaturePipeline
from .progress import Checks, expect, finish
from .video_api import VideoApi, sha256_bytes

TOLERANCE = 1e-5
SCOPE = '업로드·파일 저장·기존 처리 재현 검사. 작업 접수·Kafka·모바일·정확도 평가는 아님.'
REFUSED_FILES = (('가짜 MP4 파일 거부 HTTP 422', lambda video: b'not a video', 'INVALID_VIDEO'),
                 ('잘린 MP4 파일 거부 HTTP 422', lambda video: video[:64], 'INVALID_VIDEO'),
                 ('빈 파일 거부 HTTP 422', lambda video: b'', 'EMPTY_VIDEO'))


class UploadCheck:
    """영상 하나로 검사하며 결과를 output 폴더에 저장합니다."""

    def __init__(self, port, video, pipeline_dir, results):
        self.port = port
        self.api = VideoApi(port)
        self.video = video
        self.pipeline_dir = pipeline_dir
        self.output = new_run_folder(results)
        self.checks = Checks()

    def run(self):
        """(검사 기록, 기록 경로)를 돌려줍니다."""
        health = self._ready()
        data = self.video.read_bytes()
        record = self._stored(data)
        difference = self._same_features(self._downloaded(record))
        self._refused(data)
        self._too_long(health['limits']['max_request_bytes'])
        report = {'checks': self.checks.names, 'passed': len(self.checks), 'upload_response': record,
                  'source_video': str(self.video.resolve()), 'source_sha256': record['sha256'],
                  'downloaded_sha256': record['sha256'], 'max_feature_difference': difference,
                  'processing_report': 'processing/report.json', 'scope': SCOPE}
        return report, finish(self.output, 'upload_check.json', report)

    def _ready(self):
        status, health = self.api.request('/health')
        expect(status == 200 and health['stage'] == 'upload-only')
        self.checks.passed('업로드 서버 준비 상태')
        return health

    def _stored(self, data):
        status, record = self.api.upload(data)
        expect(status == 201 and record['status'] == 'stored')
        self.checks.passed('커피 영상 업로드 HTTP 201·파일 ID 반환')
        expect(record['sha256'] == sha256_bytes(data) and record['bytes'] == len(data))
        self.checks.passed('원본과 저장 파일의 SHA-256·용량 일치')
        status, metadata = self.api.stored(record['file_id'])
        expect(status == 200 and metadata == record)
        self.checks.passed('파일 ID로 저장 정보 조회')
        return record

    def _downloaded(self, record):
        path = self.output / 'downloaded_coffee.mp4'
        path.write_bytes(self.api.download(record['file_id'])[1])
        expect(sha256_bytes(path.read_bytes()) == record['sha256'])
        self.checks.passed('저장본 다운로드·원본 바이트 해시 일치')
        return path

    def _same_features(self, video):
        """내려받은 영상을 처리해 기준 특징과의 가장 큰 차이를 돌려줍니다."""
        import numpy as np
        folder = self.pipeline_dir.resolve()
        if not (folder / PIPELINE_COMMAND).is_file():
            raise FileNotFoundError('영상 처리 모듈 위치를 --pipeline-dir로 지정하세요.')
        report = VideoFeaturePipeline(folder / 'model', folder / 'models').process(video, self.output / 'processing')
        baseline = read_json(folder / 'reference/coffee_reference.json')
        before = load_arrays(folder / 'reference/coffee_input_features.npz')
        after = load_arrays(self.output / 'processing/input_features.npz')
        for name in ('video_sha256', 'model_sha256', 'asset_sha256', 'selected_source_frames_1based'):
            expect(report[name] == baseline[name], name)
        expect(report['candidate']['class_id'] == 'coffee')
        expect(np.array_equal(before['joint_mask'], after['joint_mask']))
        expect(np.allclose(before['X'], after['X'], rtol=TOLERANCE, atol=TOLERANCE))
        self.checks.passed('저장본의 커피 후보·기존 특징 재현')
        return float(np.abs(before['X'] - after['X']).max())

    def _refused(self, data):
        for name, make_file, code in REFUSED_FILES:
            status, error = self.api.upload(make_file(data))
            expect(status == 422 and error['detail']['code'] == code)
            self.checks.passed(name)
        expect(self.api.upload(data, filename='coffee.txt')[0] == 415)
        self.checks.passed('허용하지 않은 확장자 거부 HTTP 415')
        expect(self.api.stored(str(uuid.uuid4()))[0] == 404)
        self.checks.passed('없는 파일 ID 조회 HTTP 404')

    def _too_long(self, limit):
        """큰 파일을 보내지 않고, 상한을 넘는 길이를 적은 것만으로 거부되는지 봅니다."""
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=15)
        try:
            connection.putrequest('POST', '/v1/videos')
            connection.putheader('Content-Type', 'multipart/form-data; boundary=probe')
            connection.putheader('Content-Length', str(limit + 1))
            connection.endheaders()
            response = connection.getresponse()
            expect(response.status == 413)
            response.read()
        finally:
            connection.close()
        self.checks.passed('요청 본문 선언 용량 제한 HTTP 413')
