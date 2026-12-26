"""촬영 영상에서 버튼으로 실제 동작 시작·끝을 지정하고 저장."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import sha256_file
from ksl.common.folders import KSL_DATA, RECORDINGS, latest_recording
from ksl.review.gesture import GestureSelector
from ksl.vision.video import opened, video_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, help='생략하면 가장 최근 웹캠 녹화 영상')
    args = parser.parse_args()
    video = (args.video or latest_recording(RECORDINGS, '먼저 웹캠으로 영상을 촬영하세요.')).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    video_hash = sha256_file(video)
    with opened(video) as capture:
        info = video_info(capture)
        if info.frames < 1 or not 0 < info.fps < 1000:
            raise ValueError('영상 FPS와 프레임 수를 확인하세요.')
        GestureSelector(video, video_hash, capture, info, KSL_DATA / 'gesture_selections').run()


if __name__ == '__main__':
    main()
