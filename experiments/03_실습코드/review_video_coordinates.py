"""Review existing coordinates over the original video without changing data."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import resolve_saved_path
from ksl.landmarks import present_hands
from ksl.review.coordinates import DetectedCoordinatesView, load_detected, ranges
from ksl.review.player import play
from ksl.vision.video import opened


def print_missing(valid, times):
    """손 좌표가 없는 구간을 프레임 번호와 시각으로 출력합니다."""
    left, right = present_hands(valid)
    for name, flags in (('왼손 좌표 없음', ~left), ('오른손 좌표 없음', ~right), ('양손 좌표 모두 없음', ~left & ~right)):
        print(f'\n{name}: {int(flags.sum())}/{len(valid)} 프레임')
        for start, end in ranges(flags):
            print(f'  프레임 {start + 1}~{end + 1} / {times[start]:.3f}~{times[end]:.3f}초 (프레임 시각)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path, required=True)
    parser.add_argument('--video', type=Path, help='Override original video location')
    args = parser.parse_args()
    meta, points, valid, times = load_detected(args.coordinates.resolve())
    print_missing(valid, times)
    print('\nN: 다음 한쪽 이상 미검출 구간 / B: 다음 양손 미검출 구간')
    print('A/D: 이전/다음 프레임 / SPACE: 재생/정지 / R: 처음 / Q: 종료')
    print('손 좌우는 저장된 MediaPipe 분류입니다. 충돌 발생 프레임 번호는 기존 파일에 없어 특정할 수 없습니다.')
    video = args.video.resolve() if args.video else resolve_saved_path(meta['source_video'])
    with opened(video, f'원본 영상을 열 수 없습니다: {video}') as capture:
        fps = float(meta['fps_from_metadata'])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('저장된 FPS가 올바르지 않습니다.')
        play(capture, DetectedCoordinatesView(points, valid, times, fps))


if __name__ == '__main__':
    main()
