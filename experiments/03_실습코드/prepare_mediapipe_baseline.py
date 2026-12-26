"""124개 MediaPipe 배치 결과의 검사·품질 집계·기존 촬영 코드 분할 유지."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, require_empty
from ksl.datasets.mediapipe_baseline import build_baseline, latest_full_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=KSL_DATA)
    parser.add_argument('--batch-report', type=Path)
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'mediapipe_baseline_v1')
    args = parser.parse_args()
    require_empty(args.output, '결과 폴더가 이미 있습니다. 확인 후 다른 --output 경로를 사용하세요.')
    batch_path = args.batch_report or latest_full_batch(args.data_root / 'mediapipe_batch_v1')
    summary = build_baseline(args.data_root, batch_path.resolve(), args.output)
    print('전체 124개 결과와 해시 검사: 통과')
    print('배열 크기:', tuple(summary['shape']))
    print('분할:', summary['split_counts'])
    print('동작 중 검출됐지만 배정 보류가 있는 영상:', summary['samples_with_any_unassigned_word_detection'])
    print('선택된 30프레임 중 손 누락이 있는 영상:', summary['samples_with_any_selected_hand_missing'])
    print('정규화 가능 30/30인 영상:', summary['samples_with_all_selected_frames_normalizable'])
    print('저장 후 재읽기 검사: 통과')
    print('결과:', args.output.resolve())
    print('자동 제외·모델 학습 없음. 177개 특징은 XY 118개와 마스크 59개입니다.')


if __name__ == '__main__':
    main()
