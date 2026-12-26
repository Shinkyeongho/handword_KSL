"""영상 업로드·작업 API에 요청을 보냅니다. 영상 관련 검사가 함께 씁니다."""
import hashlib
import json
import uuid

from ..common.http import send
from .progress import client_key

TIMEOUT_SECONDS = 40


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


class VideoApi:
    """서버 주소 하나에 영상을 올리고, 작업을 접수하고 조회합니다."""

    def __init__(self, port):
        self.base_url = f'http://127.0.0.1:{port}'

    def request(self, path, data=None, content_type=None):
        """(상태 번호, JSON 응답)입니다. JSON이 아닌 응답은 {'text': 내용}으로 돌려줍니다."""
        headers = {'Content-Type': content_type} if content_type else {}
        status, raw = send(self.base_url + path, data, headers, TIMEOUT_SECONDS)
        try:
            return status, json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return status, {'text': raw.decode('utf-8', errors='replace')}

    def upload(self, data, filename='coffee.mp4'):
        boundary = 'ksl-upload-' + uuid.uuid4().hex
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="{filename}"\r\n'
                'Content-Type: video/mp4\r\n\r\n')
        body = head.encode() + data + f'\r\n--{boundary}--\r\n'.encode()
        return self.request('/v1/videos', body, 'multipart/form-data; boundary=' + boundary)

    def stored(self, file_id):
        return self.request('/v1/videos/' + file_id)

    def download(self, file_id):
        return send(f'{self.base_url}/v1/videos/{file_id}/content', timeout=TIMEOUT_SECONDS)

    def health(self):
        """영상 작업까지 받는 서버의 상태입니다."""
        return self.request('/job-health')

    def submit(self, payload):
        return self.request('/v1/video-jobs', json.dumps(payload).encode(), 'application/json')

    def job(self, sequence_id):
        return self.request('/v1/video-jobs/' + sequence_id)


def job_payload(purpose, file_id, **options):
    """검사용 작업 요청입니다. 처리할 구간은 frame_interval로 넘깁니다."""
    return {'client_request_id': client_key(purpose), 'file_id': file_id, **options}


def require_jobs_folder(folder):
    """--jobs-dir로 받은 위치가 영상 작업 폴더인지 확인합니다."""
    if not (folder / 'video_job_pipeline.py').is_file():
        raise FileNotFoundError(f'영상 작업 폴더 위치를 --jobs-dir로 지정하세요: {folder}')
