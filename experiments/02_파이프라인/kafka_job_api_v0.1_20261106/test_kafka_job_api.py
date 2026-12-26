"""실제 Kafka 요청 소비·완료 이벤트·MongoDB 저장을 검증합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.kafka_jobs import KafkaJobCheck
from ksl.common.names import LOCAL_BROKER
from ksl.jobs.pipelines import FEATURE_DATABASE, FEATURE_PREFIX
from ksl.models.predictor import SignFeaturePredictor

HERE = Path(__file__).resolve().parent
REQUEST = HERE / 'examples/request.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--database', default=FEATURE_DATABASE)
    parser.add_argument('--prefix', default=FEATURE_PREFIX)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--queue-only', action='store_true')
    mode.add_argument('--finish-pending', action='store_true')
    args = parser.parse_args()
    check = KafkaJobCheck(args.port, args.database, args.prefix, args.broker, HERE / 'results')
    if args.queue_only:
        check.queue_only(REQUEST)
        print('[PASS] 워커 없이 접수 성공·queued 유지')
        print('이제 워커를 켠 뒤 --finish-pending 검사를 실행하세요.')
        return
    if args.finish_pending:
        record = check.finish_pending()
    else:
        record = check.full_path(SignFeaturePredictor(HERE / 'model'), REQUEST)
    print('통합 검사 기록:', record)


if __name__ == '__main__':
    main()
