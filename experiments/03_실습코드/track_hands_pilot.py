"""Single-video hand assignment pilot. Not a training-data generator."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.hands.tracking import run_pilot
from ksl.review.hands import review_assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path,
                        default=KSL_DATA / 'raw_hand_diagnostics/12/NIA_SL_WORD0815_REAL12_F.json')
    parser.add_argument('--start', type=int, default=39)
    parser.add_argument('--no-preview', action='store_true', help='재생 창 없이 배정 결과만 저장')
    args = parser.parse_args()
    saved, rows, path = run_pilot(args.raw)
    print('실험 결과:', path)
    print('회색은 배정 보류입니다. 미검출 좌표를 생성하지 않으며 학습 데이터도 변경하지 않습니다.')
    if not args.no_preview:
        review_assignments(saved, rows, args.start)


if __name__ == '__main__':
    main()
