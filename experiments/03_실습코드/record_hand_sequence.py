"""SPACE: prepare for 3 s, then record coordinates for approximately 2 s.

No images are written. Use --inspect to read the latest sequence JSON.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.recording.sequences import PracticePlan, inspect_latest, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true',
                        help='Read the latest saved sequence without opening the camera')
    args = parser.parse_args()
    if args.inspect:
        inspect_latest(PracticePlan())
    else:
        record(PracticePlan())


if __name__ == '__main__':
    main()
