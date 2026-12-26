"""기존 네 영상의 고정 구간을 동일한 서버 처리 모듈로 재현·비교합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_reference import check_case
from ksl.common.folders import VIDEO_PIPELINE, stamp
from ksl.jobs.video_predictor import PIPELINE_COMMAND

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=['coffee', 'milk', 'thanks', 'cold'])
    parser.add_argument('--pipeline-dir', type=Path, default=VIDEO_PIPELINE)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    pipeline_dir = args.pipeline_dir.resolve()
    if not (pipeline_dir / PIPELINE_COMMAND).is_file():
        raise FileNotFoundError('영상 처리 패키지 위치가 다릅니다. --pipeline-dir로 안쪽 폴더를 지정하세요.')
    check_case(args.case, pipeline_dir, HERE / 'reference', HERE / 'results' / stamp() / args.case, args.video)


if __name__ == '__main__':
    main()
