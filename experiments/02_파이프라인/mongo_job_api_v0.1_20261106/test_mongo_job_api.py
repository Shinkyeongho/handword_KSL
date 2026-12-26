"""HTTP 검사와 MongoDB 문서의 일치를 확인합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.mongo_jobs import check_mongo_job
from ksl.jobs.mongo_store import DATABASE
from ksl.models.predictor import SignFeaturePredictor

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--database', default=DATABASE)
    parser.add_argument('--inspect-latest', action='store_true', help='새 작업을 만들지 않고 마지막 검사 결과 조회')
    args = parser.parse_args()
    engine = None if args.inspect_latest else SignFeaturePredictor(HERE / 'model')
    record = check_mongo_job(args.port, args.database, HERE / 'results', engine, HERE / 'examples/request.json')
    print('MongoDB 검증 기록:', record)


if __name__ == '__main__':
    main()
