"""Experimental anatomical hand assignment using Pose wrists, without training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.hands.pose_matching import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--coordinates', type=Path, required=True)
    args = parser.parse_args()
    comparison, outputs = run_experiment(args.raw, args.coordinates)
    print(to_json(comparison))
    print('정확도는 측정하지 않았습니다. 누락 감소만으로 성공이라고 판단하지 마세요.')
    print('배정 보류는 좌표 없음으로 저장되며 원시 검출은 별도 JSON에 보존됩니다.')
    for path in outputs:
        print(f'저장: {path}')


if __name__ == '__main__':
    main()
