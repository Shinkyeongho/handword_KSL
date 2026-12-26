"""Audit and compare raw XY with inverse-normalized saved model input, read-only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import write_json
from ksl.common.folders import KSL_DATA, stamp
from ksl.datasets.input_audit import audit, review_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=KSL_DATA / 'aihub_baseline_v1')
    parser.add_argument('--sequence', default='NIA_SL_WORD0815_REAL12_F')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--report-dir', type=Path, default=KSL_DATA / 'model_input_review')
    args = parser.parse_args()
    result = audit(args.dataset, args.sequence)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    target = args.report_dir / f'{args.sequence}_{stamp()}.json'
    write_json(target, result.report, allow_nan=True)
    print('시퀀스:', args.sequence)
    print('원본 프레임/시각 대응 검사: 통과')
    print('마스크 일치 검사: 통과')
    print(f"정규화 복원 최대 차이: {result.report['max_roundtrip_difference_pixels']:.6f}px")
    print('결과:', target.resolve())
    print('이 검사는 제공 좌표 자체의 영상 지연을 검증하지 않습니다. 모델과 원본 파일은 변경하지 않습니다.')
    if not args.check_only:
        review_input(result)


if __name__ == '__main__':
    main()
