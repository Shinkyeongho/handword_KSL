"""기존 원시 손·상체 결과를 재사용해 새 손 배정 규칙의 기준선 데이터 구성."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, require_empty
from ksl.datasets.assignment_v2 import build_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=KSL_DATA)
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'assignment_v2_baseline_v1')
    args = parser.parse_args()
    require_empty(args.output, '결과가 이미 있습니다. 확인 후 다른 --output 경로를 사용하세요.')
    shape, summary = build_baseline(args.data_root / 'mediapipe_baseline_v1', args.output)
    print('구성 완료:', shape, '/ 저장 후 재읽기 통과')
    print('손 관측 증가 영상:', summary['samples_with_more_hand_observations'],
          '/ 감소 영상:', summary['samples_with_fewer_hand_observations'])
    print('선택 프레임의 손 관측 순증가:', summary['net_hand_frame_gain'])
    print('결과:', args.output.resolve())
    print('영상 재추론·기존 모델 변경·학습 없음.')


if __name__ == '__main__':
    main()
