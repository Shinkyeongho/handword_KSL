"""Build raw word-interval arrays from preflight candidates; no normalization/training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import read_rows
from ksl.common.folders import KSL_DATA
from ksl.datasets.aihub_segments import build_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'aihub_word_segments')
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    if not rows or len({row['video'] for row in rows}) != len(rows):
        raise ValueError('목록이 비었거나 영상 경로가 중복됩니다.')
    report, summary = build_all(rows, args.output)
    print('\n=== 동작 구간 저장 요약 ===')
    print(f"대상 {len(rows)}개 / 성공 {summary['success']}개 / 실패 {summary['failed']}개")
    print(f"누락 위치 유지: {summary['missing_frame_slots_preserved']}프레임")
    print(f'결과표: {report.resolve()}')
    print('원시 좌표 저장 단계입니다. 정규화/30프레임 변환/모델 학습은 실행하지 않았습니다.')


if __name__ == '__main__':
    main()
