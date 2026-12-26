"""로컬 업로드 시제품의 별도 프로세스 영상 검사."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.uploads.probe import probe_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', required=True)
    parser.add_argument('--max-seconds', type=float, default=10)
    parser.add_argument('--max-side', type=int, default=1920)
    parser.add_argument('--max-frames', type=int, default=1000)
    args = parser.parse_args()
    code, answer = probe_answer(args.path, args.max_seconds, args.max_side, args.max_frames)
    print(json.dumps(answer, ensure_ascii=False))
    return code


if __name__ == '__main__':
    sys.exit(main())
