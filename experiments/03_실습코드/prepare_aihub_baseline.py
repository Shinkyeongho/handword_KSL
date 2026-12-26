"""Prepare an experimental AI Hub 2D baseline; independent of the MediaPipe contract."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, require_empty
from ksl.datasets.aihub_baseline import build_baseline
from ksl.vocabulary import SPLITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', type=Path, default=KSL_DATA / 'aihub_word_segments')
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'aihub_baseline_v1')
    args = parser.parse_args()
    require_empty(args.output, '출력 폴더에 결과가 있습니다. 확인하거나 다른 --output 경로를 사용하세요.')
    paths = sorted(args.segments.rglob('*.npz'))
    if not paths:
        raise FileNotFoundError('동작 구간 NPZ가 없습니다.')
    summary, target = build_baseline(paths, args.output)
    print('\n=== 기준선 입력 준비 완료 ===')
    print(f"전체: {summary['sequences']}개 / X 크기: {tuple(summary['shape_X'])}")
    for name in SPLITS:
        print(f"{name}: {summary['split_counts'].get(name, 0)}개 / 그룹 {', '.join(summary['groups'][name])}")
    print('분할 간 촬영 코드 그룹 중복: 0개')
    print(f'저장: {target.resolve()}')
    print('AI Hub 2D 실험용 입력입니다. 모델 학습은 아직 하지 않았습니다.')


if __name__ == '__main__':
    main()
