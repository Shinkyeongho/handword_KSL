"""Select a labeled time interval; preserve AI Hub coordinates separately from MediaPipe."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.datasets.aihub_clip import save_word_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--keypoints', type=Path, required=True)
    parser.add_argument('--labels-tar', type=Path, required=True)
    parser.add_argument('--label', default='감사')
    args = parser.parse_args()
    meta, arrays, output = save_word_clip(args.video.resolve(), args.keypoints, args.labels_tar, args.label,
                                          KSL_DATA / 'aihub_word_clips')
    print(f'단어: {args.label}')
    print(f"라벨 구간: {meta['label_start_seconds']:.3f} ~ {meta['label_end_seconds']:.3f}초")
    print(f"선택: {meta['first_frame_1based']} ~ {meta['last_frame_1based']}프레임 / {meta['selected_frames']}개")
    print(f"2D 좌표: {arrays['xy'].shape} / 3D 좌표: {arrays['xyz'].shape}")
    print('원본 좌표 유지. 정규화/30프레임 변환/모델 학습은 실행하지 않았습니다.')
    print(f'저장: {output}')
    print(f"메타데이터: {output.with_suffix('.json')}")


if __name__ == '__main__':
    main()
