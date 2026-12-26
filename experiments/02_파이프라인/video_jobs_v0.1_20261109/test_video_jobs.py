"""실제 HTTP·MongoDB·Kafka에서 커피 영상 작업을 검증합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_jobs import VideoJobCheck
from ksl.common.folders import COFFEE_VIDEO
from ksl.common.names import LOCAL_BROKER
from ksl.jobs.pipelines import VIDEO_DATABASE, VIDEO_PREFIX

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--video', type=Path, default=COFFEE_VIDEO)
    parser.add_argument('--database', default=VIDEO_DATABASE)
    parser.add_argument('--prefix', default=VIDEO_PREFIX)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    args = parser.parse_args()
    check = VideoJobCheck(args.port, args.database, args.prefix, args.broker)
    sequence_id, output = check.run(args.video, HERE / 'results')
    print('\n검사 완료:', len(check.checks), '개 PASS')
    print('작업 ID:', sequence_id)
    print('검사 기록:', output)


if __name__ == '__main__':
    main()
