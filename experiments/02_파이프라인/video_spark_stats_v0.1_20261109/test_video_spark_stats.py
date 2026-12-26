"""커피 영상의 실제 완료 이벤트와 중복 재전달로 Spark 통계를 검사합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_api import require_jobs_folder
from ksl.checks.video_stats import VideoStatsCheck
from ksl.common.folders import COFFEE_VIDEO, VIDEO_JOBS
from ksl.common.names import LOCAL_BROKER
from ksl.jobs.pipelines import VIDEO_PREFIX

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--prefix', default=VIDEO_PREFIX)
    parser.add_argument('--stats-database', default='ksl_demo_video_stream_stats_v1')
    parser.add_argument('--jobs-dir', type=Path, default=VIDEO_JOBS)
    parser.add_argument('--video', type=Path, default=COFFEE_VIDEO)
    args = parser.parse_args()
    require_jobs_folder(args.jobs_dir)
    check = VideoStatsCheck(args.port, args.stats_database, args.prefix, args.broker)
    output = check.run(args.video, HERE / 'results')
    print('\n검사 완료:', len(check.checks), '개 PASS')
    print('검사 기록:', output)


if __name__ == '__main__':
    main()
