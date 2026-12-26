"""우유·감사·춥다의 고정 영상을 API부터 Spark 통계까지 검증합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_api import require_jobs_folder
from ksl.checks.video_words import WORDS, WordCheck, find_references
from ksl.common.folders import RECORDINGS, VIDEO_JOBS
from ksl.common.names import LOCAL_BROKER
from ksl.jobs.pipelines import VIDEO_PREFIX

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=[*WORDS, 'all'], default='all')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--prefix', default=VIDEO_PREFIX)
    parser.add_argument('--stats-database', default='ksl_demo_video_stream_stats_v1')
    parser.add_argument('--jobs-dir', type=Path, default=VIDEO_JOBS)
    parser.add_argument('--recordings', type=Path, default=RECORDINGS)
    args = parser.parse_args()
    require_jobs_folder(args.jobs_dir)
    words = WORDS if args.case == 'all' else (args.case,)
    references = find_references(words, HERE / 'reference', args.recordings)
    check = WordCheck(args.port, args.broker, args.prefix, args.stats_database, HERE / 'results')
    summary = check.run(references)
    print('\n검사 완료:', summary['passed'], '개 PASS /', len(words), '개 단어')
    print('검사 기록:', check.summary_path)


if __name__ == '__main__':
    main()
