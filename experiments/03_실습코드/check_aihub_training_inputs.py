"""Check selected videos, label intervals and coordinate names before preprocessing."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import read_rows
from ksl.common.folders import KSL_DATA
from ksl.datasets.aihub_inputs import check_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--angle', default='F', choices=['F', 'D', 'L', 'R', 'U'])
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'aihub_preflight')
    args = parser.parse_args()
    rows = [row for row in read_rows(args.manifest) if row['angle'] == args.angle]
    if not rows:
        raise ValueError('해당 각도의 데이터가 없습니다.')
    if len({row['video'] for row in rows}) != len(rows):
        raise ValueError('중복 영상 경로가 있습니다.')
    report_path, counts = check_inputs(args.manifest, rows, args.angle, args.output)
    print('\n=== 검사 요약 ===')
    print(f"대상 {len(rows)}개 / 검사 통과 {counts['checked']}개 / 경고 포함 {counts['checked_with_warning']}개 "
          f"/ 확인 필요 {counts['needs_review']}개")
    print(f'검사표: {report_path.resolve()}')
    print('누락 경고는 유지합니다. 아직 전처리 배열 생성이나 모델 학습을 실행하지 않았습니다.')


if __name__ == '__main__':
    main()
