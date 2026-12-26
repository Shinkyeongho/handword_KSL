"""워커 중단·복구와 Spark 체크포인트 재시작을 단계별로 검증합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.recovery import STAGES, RecoveryCheck, Session
from ksl.checks.video_api import require_jobs_folder
from ksl.common.files import read_json, to_json
from ksl.common.folders import RECORDINGS, VIDEO_JOBS, VIDEO_STATS, stamp
from ksl.common.mongo import connect
from ksl.common.names import LOCAL_BROKER
from ksl.jobs.pipelines import VIDEO_DATABASE, VIDEO_PREFIX

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=list(STAGES))
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--prefix', default=VIDEO_PREFIX)
    parser.add_argument('--jobs-database', default=VIDEO_DATABASE)
    parser.add_argument('--stats-database', default='ksl_demo_video_stream_stats_v1')
    parser.add_argument('--jobs-dir', type=Path, default=VIDEO_JOBS)
    parser.add_argument('--recordings', type=Path, default=RECORDINGS)
    parser.add_argument('--checkpoint', type=Path, default=VIDEO_STATS / 'runtime/video_stats_checkpoint')
    parser.add_argument('--session', type=Path, default=HERE / 'session.json')
    return parser.parse_args()


def main():
    args = parse_args()
    require_jobs_folder(args.jobs_dir)
    config = {'port': args.port, 'broker': args.broker, 'prefix': args.prefix, 'jobs_database': args.jobs_database,
              'stats_database': args.stats_database, 'checkpoint': str(args.checkpoint.resolve())}
    session = Session(args.session, config, first=args.stage == 'queue-worker')
    with connect() as client:
        reference = read_json(HERE / 'reference/coffee.json')
        check = RecoveryCheck(config, args.checkpoint, reference, args.recordings, client, session)
        check.ready()
        check.run(args.stage)
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    report = results / f'{stamp()}_{args.stage}.json'
    report.write_text(to_json(session.state), encoding='utf-8')
    print('이번 단계:', len(session['checks'].get(args.stage, [])), '개 PASS')
    print('세션:', args.session.resolve())
    print('검사 기록:', report)


if __name__ == '__main__':
    main()
