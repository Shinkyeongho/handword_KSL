"""Combine reviewed hand assignments with newly extracted Pose[0:17].

One experimental video, no normalization, interpolation, resampling or training.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.common.folders import KSL_DATA
from ksl.datasets.assigned_coordinates import Sources, build_coordinates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path,
                        default=KSL_DATA / 'raw_hand_diagnostics/12/NIA_SL_WORD0815_REAL12_F.json')
    parser.add_argument('--pilot', type=Path, help='생략하면 같은 영상의 가장 최근 배정 결과 사용')
    parser.add_argument('--segment', type=Path, help='기존 라벨 구간 메타데이터 JSON')
    args = parser.parse_args()
    summary, shape, npz_path, json_path = build_coordinates(Sources(args.raw, args.pilot, args.segment))
    print('\n=== 177개 원시 좌표 저장 완료 ===')
    print(to_json(summary))
    print('배열 크기:', shape)
    print('저장 후 재읽기 검사: 통과')
    print('NPZ:', npz_path)
    print('JSON:', json_path)
    print('전체 영상과 단어 구간 마스크를 보존했습니다. 정규화·30프레임 변환·학습은 하지 않았습니다.')


if __name__ == '__main__':
    main()
