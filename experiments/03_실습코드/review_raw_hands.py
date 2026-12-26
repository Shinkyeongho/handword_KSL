"""Preserve raw hand results independently of handedness and review on video."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import to_json
from ksl.common.folders import HAND_MODEL, KSL_DATA
from ksl.review.hands import review_raw_hands
from ksl.vision.raw_hands import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--start', type=int, default=30)
    parser.add_argument('--no-preview', action='store_true')
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    output = KSL_DATA / 'raw_hand_diagnostics' / video.parent.name / f'{video.stem}.json'
    saved = extract(video, HAND_MODEL, output)
    print(to_json(saved['summary']))
    print(f'원시 진단 저장: {output}')
    print('기존 177개 좌표 파일과 단어 라벨은 변경하지 않았습니다.')
    if not args.no_preview:
        review_raw_hands(video, saved, args.start)


if __name__ == '__main__':
    main()
