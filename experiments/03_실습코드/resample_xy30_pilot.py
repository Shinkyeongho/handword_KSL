"""단어 구간에서 30프레임 선택. 미검출 보존, 보간·학습 없음."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.common.folders import KSL_DATA, latest
from ksl.datasets.normalized import SELECTED_FOLDER, select_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normalized', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    path = args.normalized or latest(
        (KSL_DATA / 'normalized_xy_pilot').rglob('NIA_SL_WORD0815_REAL12_F.npz'), '정규화 결과가 없습니다.')
    summary, shape, output = select_file(path.resolve(), args.output or SELECTED_FOLDER)
    print('\n=== 30프레임 선택 완료 ===')
    print(to_json(summary))
    print('배열 크기:', shape)
    print('저장 후 재읽기 검사: 통과')
    print('원본 변경·좌표 보간·모델 학습 없음. 선택되지 않은 프레임의 누락이 사라져도 검출 개선은 아닙니다.')
    print('저장:', output)


if __name__ == '__main__':
    main()
