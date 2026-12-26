"""로컬 단일 API·단일 워커용 MongoDB Outbox + Kafka 처리 경로."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.common.mongo import connect
from ksl.common.names import LOCAL_BROKER, check_database, topics
from ksl.jobs.events import init_topics
from ksl.jobs.pipelines import FEATURE_DATABASE, FEATURE_PREFIX, feature_service, feature_worker
from ksl.models.predictor import SignFeaturePredictor
from ksl.serving.job_server import JobServer, serve_until_stopped

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['init', 'api', 'worker'])
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--database', default=FEATURE_DATABASE)
    parser.add_argument('--prefix', default=FEATURE_PREFIX)
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    check_database(args.database)
    if args.role == 'init':
        init_topics(args.broker, args.prefix)
        print('토픽 3개 생성·확인 완료:', topics(args.prefix))
        return
    predictor = SignFeaturePredictor(HERE / 'model')
    client = connect(socketTimeoutMS=10000)
    places = (args.database, args.prefix, args.broker)
    if args.role == 'worker':
        print('인식 워커 시작: 종료 Ctrl+C', flush=True)
        feature_worker(client, predictor, *places).run()
        return
    server = JobServer(args.port)
    server.service = service = feature_service(client, predictor, *places)
    service.publisher.start()
    print(f'Kafka 작업 API: http://127.0.0.1:{args.port} / DB: {args.database}', flush=True)
    print('추론은 별도 워커에서 실행합니다. 종료 Ctrl+C', flush=True)
    serve_until_stopped(server, service.close)


if __name__ == '__main__':
    main()
