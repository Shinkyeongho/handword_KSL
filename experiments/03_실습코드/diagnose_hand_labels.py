"""Print raw handedness results; do not overwrite existing coordinates."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import HAND_MODEL
from ksl.hands.labels import print_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--start', type=int, default=30, help='1-based inclusive frame')
    parser.add_argument('--end', type=int, default=39, help='1-based inclusive frame')
    args = parser.parse_args()
    if not 1 <= args.start <= args.end:
        raise ValueError('프레임 범위를 확인하세요.')
    print_labels(args.video.resolve(), HAND_MODEL, args.start, args.end)


if __name__ == '__main__':
    main()
