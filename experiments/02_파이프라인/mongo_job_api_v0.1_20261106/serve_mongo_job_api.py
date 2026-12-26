"""MongoDB에 작업과 결과를 저장하는 로컬 단일 인스턴스 시제품."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pymongo.errors import PyMongoError

from ksl.common.mongo import connect
from ksl.common.names import check_database
from ksl.jobs.local_service import LocalJobService
from ksl.jobs.mongo_store import COLLECTION, DATABASE, MongoJobStore
from ksl.models.predictor import SignFeaturePredictor
from ksl.serving.job_server import JobServer, serve_until_stopped

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--model-dir', type=Path, default=HERE / 'model')
    parser.add_argument('--database', default=DATABASE)
    args = parser.parse_args()
    check_database(args.database, '별도 실습 DB 이름은 ksl_demo_로 시작해야 합니다.')
    predictor = SignFeaturePredictor(args.model_dir)
    client = connect(connectTimeoutMS=5000, socketTimeoutMS=10000)
    # 포트를 먼저 확보해, 이미 실행 중인 서버의 작업을 실패로 바꾸지 않습니다.
    server = JobServer(args.port)
    try:
        server.service = LocalJobService(MongoJobStore(client, args.database), predictor)
    except PyMongoError:
        server.server_close()
        client.close()
        raise SystemExit('MongoDB 접속·읽기·쓰기·인덱스 생성 권한을 확인하세요. 인증 URI는 화면에 출력하지 않습니다.')
    print(f'MongoDB 비동기 API: http://127.0.0.1:{args.port}', flush=True)
    print(f'저장 위치: {args.database}.{COLLECTION}', flush=True)
    print('단일 인스턴스 전용. 이 창 유지 / 종료 Ctrl+C / Kafka·AWS 연결 전', flush=True)
    serve_until_stopped(server, server.service.close)


if __name__ == '__main__':
    main()
