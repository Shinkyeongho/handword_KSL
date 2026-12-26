"""Labelled collection: SPACE to prepare for 3 s, then record coordinates.

No images are written. Use --inspect to read the latest sequence JSON.
"""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.recording.sequences import Word, WordPlan, inspect_latest, record

WORDS = {'hello': '안녕하세요', 'thanks': '고맙습니다'}
SAFE_NAME = re.compile(r'[A-Za-z0-9_-]{1,48}')


def read_plan():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true',
                        help='Read the latest saved sequence without opening the camera')
    parser.add_argument('--word', choices=WORDS, required=True, help='hello or thanks')
    parser.add_argument('--person', required=True, help='Pseudonymous performer ID, e.g. p01')
    parser.add_argument('--session', required=True, help='Capture session ID, e.g. s01')
    parser.add_argument('--seconds', type=float, default=3.0, help='Recording duration between 0.5 and 3 seconds')
    args = parser.parse_args()
    for name, value in (('person', args.person), ('session', args.session)):
        if not SAFE_NAME.fullmatch(value):
            parser.error(f'--{name}: use 1-48 English letters, numbers, underscore or hyphen')
    if not 0.5 <= args.seconds <= 3.0:
        parser.error('--seconds must be between 0.5 and 3.0')
    return args.inspect, WordPlan(Word(args.word, WORDS[args.word], args.person, args.session), args.seconds)


def main():
    inspect, plan = read_plan()
    if inspect:
        inspect_latest(plan)
    else:
        record(plan)


if __name__ == '__main__':
    main()
