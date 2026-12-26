"""Extract raw hands + pose[0:17] from one video; no training or resampling."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.common.folders import HAND_MODEL, POSE_MODEL
from ksl.datasets.ksl_raw import extract_video
from ksl.datasets.ksl_videos import VIDEO_NAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file() or not VIDEO_NAME.fullmatch(video.name):
        raise ValueError('영상 경로와 파일명(예: 00_01.MP4)을 확인하세요.')
    for path in (HAND_MODEL, POSE_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f'모델 파일이 없습니다: {path}')
    summary, shape, paths = extract_video(video, HAND_MODEL, POSE_MODEL)
    print('\n좌표 추출 완료 — 학습 전 원시 좌표입니다.')
    print(to_json(summary))
    print(f'배열 크기: {shape}')
    for path in paths:
        print(f'저장: {path}')


if __name__ == '__main__':
    main()
