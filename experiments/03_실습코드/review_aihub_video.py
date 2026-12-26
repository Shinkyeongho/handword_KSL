"""Overlay AI Hub 2D keypoints on the matching original video; read-only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.datasets.aihub_keypoints import load_frames
from ksl.review.aihub import AihubView
from ksl.review.player import play
from ksl.vision.video import opened, usable_fps, video_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--keypoints', type=Path, required=True)
    parser.add_argument('--start', type=int, default=1)
    args = parser.parse_args()
    frames = load_frames(args.keypoints, args.video.stem)
    with opened(args.video.resolve(), f'원본 영상을 열 수 없습니다: {args.video}') as capture:
        info = video_info(capture)
        if not usable_fps(info.fps):
            raise ValueError('영상 FPS를 확인하세요.')
        if info.frames != len(frames):
            raise ValueError(f'영상 메타데이터 프레임 {info.frames}개 != 좌표 {len(frames)}개. 동기화를 확인해야 합니다.')
        if not 1 <= args.start <= len(frames):
            raise ValueError('시작 프레임이 범위를 벗어납니다.')
        print(f'영상/좌표: {info.frames}/{len(frames)}프레임 | 영상 FPS: {info.fps}')
        print('원본 크기:', info.width, 'x', info.height)
        print('가정: 좌표 번호 0을 영상 첫 프레임에 연결하며, 2D XY를 원본 픽셀 좌표로 사용합니다.')
        print('재생 창은 프레임을 1부터 표시합니다. 원본 파일은 수정하지 않습니다.')
        play(capture, AihubView(frames, info.fps), args.start - 1)


if __name__ == '__main__':
    main()
