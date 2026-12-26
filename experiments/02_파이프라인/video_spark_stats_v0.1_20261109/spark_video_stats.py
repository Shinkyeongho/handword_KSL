"""Kafka 결과 이벤트를 읽어 MongoDB 원장과 Spark 통계를 갱신하는 소규모 시제품."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.common.names import LOCAL_BROKER, check_database, check_prefix
from ksl.stats.event_rules import VIDEO_RULES
from ksl.stats.stream import StatsStream, run_stream

CHECKPOINT = Path(__file__).resolve().parent / 'runtime/video_stats_checkpoint'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--prefix', default='ksl.video.recognition')
    parser.add_argument('--database', default='ksl_demo_video_stream_stats_v1')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--once', action='store_true', help='현재 쌓인 이벤트를 처리하고 종료')
    args = parser.parse_args()
    check_database(args.database, '실습 통계 DB 이름을 확인하세요.')
    check_prefix(args.prefix)
    stream = StatsStream('ksl-video-recognition-statistics', VIDEO_RULES, args.broker, args.prefix, args.database,
                         args.checkpoint)
    run_stream(stream, args.once)


if __name__ == '__main__':
    main()
