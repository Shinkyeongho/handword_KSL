"""노트북 웹캠: SPACE → 준비 3초 → 녹화 5초 → 자동 저장."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import RECORDINGS
from ksl.recording.clips import record_clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0, help='기본 노트북 카메라 번호')
    parser.add_argument('--countdown', type=float, default=3.0, help='녹화 전 준비 시간. 바로 시작하려면 0')
    parser.add_argument('--output', type=Path, default=RECORDINGS, help='저장 폴더')
    args = parser.parse_args()
    if not math.isfinite(args.countdown) or args.countdown < 0:
        raise ValueError('준비 시간은 유한한 0 이상의 숫자여야 합니다.')
    record_clips(args.camera, args.countdown, args.output)


if __name__ == '__main__':
    main()
