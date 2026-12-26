"""저장한 영상의 파일 ID와 처리할 구간으로 접수하는 요청을 읽습니다."""
from .errors import ApiError
from .requests import JobRequest, request_fingerprint, request_key

FIELDS = {'client_request_id', 'file_id', 'frame_interval'}


class VideoRequestReader:
    """영상 저장소에서 파일을 확인하고, 처리에 필요한 버전을 함께 적습니다."""

    def __init__(self, store, version, pipeline_hash):
        self.store = store
        self.version = version
        self.pipeline_hash = pipeline_hash

    def read(self, payload):
        if not isinstance(payload, dict) or set(payload) - FIELDS:
            raise ApiError(422, 'INVALID_REQUEST', '허용한 요청 필드를 확인하세요.')
        key = request_key(payload, '요청 키는 영문·숫자·밑줄·하이픈 1~80자입니다.')
        file_id = payload.get('file_id')
        if not isinstance(file_id, str):
            raise ApiError(422, 'INVALID_FILE_ID', 'file_id 문자열이 필요합니다.')
        record, _ = self.store.get(file_id)
        value = {'file_id': file_id, 'video_sha256': record['sha256'],
                 'frame_interval': _interval(payload, record['video_info']['frames']),
                 'pipeline_version': self.version, 'pipeline_sha256': self.pipeline_hash}
        return JobRequest(key, value, request_fingerprint(value))


def _interval(payload, frames):
    """처리할 구간입니다. 보내지 않으면 영상 전체를 씁니다."""
    interval = payload.get('frame_interval', {'start': 1, 'end': frames})
    if (not isinstance(interval, dict) or set(interval) != {'start', 'end'}
            or any(type(interval[name]) is not int for name in ('start', 'end'))
            or not 1 <= interval['start'] <= interval['end'] <= frames):
        raise ApiError(422, 'INVALID_FRAME_INTERVAL', '구간은 1부터 시작하며 끝 번호를 포함해야 합니다.')
    return interval
