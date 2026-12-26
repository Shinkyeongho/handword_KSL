"""영상을 실제로 끝까지 읽어, 제한 안의 정상 영상인지 확인합니다.

이상한 파일 때문에 디코더가 멈춰도 서버가 함께 멈추지 않도록 별도 프로세스에서 실행합니다.
"""
from ..vision.video import codec_name, opened, read_frames, usable_fps, video_info

MAX_FPS = 240
TIMESTAMP_BASIS = '프레임 번호 / 명목 FPS. VFR·회전 호환성 별도 검증 전.'


class LimitExceeded(Exception):
    """영상은 정상이지만 길이·해상도·프레임 제한을 넘었습니다."""


def probe(path, max_seconds, max_side, max_frames):
    """영상 정보를 돌려줍니다. 정상 영상이 아니면 ValueError, 제한을 넘으면 LimitExceeded입니다."""
    with opened(path, check=False) as capture:
        if not capture.isOpened():
            raise ValueError('영상을 열 수 없습니다.')
        info = video_info(capture)
        if not usable_fps(info.fps, MAX_FPS) or info.frames <= 0 or min(info.width, info.height) <= 0:
            raise ValueError('영상 FPS·크기·프레임 정보를 확인하세요.')
        if info.frames > max_frames or info.frames / info.fps > max_seconds or max(info.width, info.height) > max_side:
            raise LimitExceeded('영상 길이·해상도·프레임 제한을 초과했습니다.')
        codec, count = codec_name(capture), _count_frames(capture, max_side, max_frames)
    if count != info.frames:
        raise ValueError('전체 프레임을 정상적으로 읽지 못했습니다.')
    return {'frames': count, 'width': info.width, 'height': info.height, 'fps': info.fps,
            'duration_seconds': count / info.fps, 'codec_fourcc': codec, 'timestamp_basis': TIMESTAMP_BASIS}


def _count_frames(capture, max_side, max_frames):
    """파일에 적힌 값이 틀릴 수 있어 실제로 읽은 프레임에도 제한을 적용합니다."""
    count = 0
    for count, image in enumerate(read_frames(capture), 1):
        if count > max_frames or max(image.shape[:2]) > max_side:
            raise ValueError('실제 디코딩 결과가 제한을 초과했습니다.')
    return count


def probe_answer(path, max_seconds, max_side, max_frames):
    """(종료 코드, 출력할 답)입니다. VideoStore가 이 답을 읽습니다."""
    try:
        return 0, {'ok': True, 'video_info': probe(path, max_seconds, max_side, max_frames)}
    except LimitExceeded as error:
        return 2, {'ok': False, 'code': 'VIDEO_LIMIT_EXCEEDED', 'message': str(error)}
    except ValueError as error:
        return 2, {'ok': False, 'code': 'INVALID_VIDEO', 'message': str(error)}
