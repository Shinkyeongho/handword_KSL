"""영상 파일과 카메라를 열고 닫으며, 기본 정보를 읽습니다."""
from contextlib import contextmanager
from dataclasses import dataclass
import math


@contextmanager
def opened(source, message='영상을 열 수 없습니다.', check=True):
    """영상 파일이나 카메라를 열고, 끝나면 반드시 닫습니다."""
    import cv2
    capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    try:
        if check and not capture.isOpened():
            raise RuntimeError(message)
        yield capture
    finally:
        capture.release()


@dataclass(frozen=True)
class VideoInfo:
    """영상 메타데이터입니다. 실제로 읽히는 프레임 수와 다를 수 있습니다."""
    fps: float
    frames: int
    width: int
    height: int


def video_info(capture):
    import cv2
    return VideoInfo(float(capture.get(cv2.CAP_PROP_FPS)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                     int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))


def codec_name(capture):
    """FourCC 숫자를 네 글자 이름으로 바꿉니다."""
    import cv2
    codec = int(capture.get(cv2.CAP_PROP_FOURCC))
    return ''.join(chr((codec >> (8 * place)) & 255) for place in range(4))


def usable_fps(fps, limit=1000):
    return math.isfinite(fps) and 0 < fps <= limit


def read_frames(capture):
    """끝까지 한 프레임씩 읽습니다."""
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def frame_time_ms(index, fps):
    """일정한 프레임 속도를 전제로 한 프레임 시각입니다."""
    return round(index * 1000 / fps)
