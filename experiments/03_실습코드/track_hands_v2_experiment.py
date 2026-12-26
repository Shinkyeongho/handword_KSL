"""한 손만 보일 때도 보수적으로 배정 후보를 유지하는 별도 실험."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.hands.tracking import V2_FOLDER, compare_versions, latest_raw_hands
from ksl.review.hands import review_assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--start', type=int, default=51)
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--output', type=Path, default=V2_FOLDER)
    args = parser.parse_args()
    raw, rows = compare_versions(args.raw.resolve() if args.raw else latest_raw_hands(), args.output)
    print('분류 모델 적용 전 실험입니다. 좌표 정확도와 예측 성능은 별도 검증이 필요합니다.')
    if not args.no_preview:
        review_assignments(raw, rows, args.start)


if __name__ == '__main__':
    main()
