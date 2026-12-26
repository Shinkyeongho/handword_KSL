"""Experimental shoulder-centered XY normalization; preserves source177 file."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.common.folders import KSL_DATA, latest
from ksl.datasets.normalized import normalize_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path)
    args = parser.parse_args()
    path = args.coordinates or latest(
        (KSL_DATA / 'mediapipe177_pilot').rglob('NIA_SL_WORD0815_REAL12_F.npz'), '177개 좌표 결과가 없습니다.')
    summary, shape, output = normalize_file(path.resolve())
    print('\n=== XY 정규화 실험 완료 ===')
    print(to_json(summary))
    print('배열 크기:', shape)
    print('저장 후 재읽기 검사: 통과')
    print('원본 177개 좌표 변경 없음. z 변환·30프레임 변환·학습 없음.')
    print('저장:', output)


if __name__ == '__main__':
    main()
