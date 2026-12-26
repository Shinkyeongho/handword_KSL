"""로컬 전용 비동기 특징 추론 시제품. SQLite 저장, 단일 추론 스레드."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.jobs.local_service import LocalJobService
from ksl.jobs.sqlite_store import SqliteJobStore
from ksl.models.predictor import SignFeaturePredictor
from ksl.serving.job_server import JobServer, serve_until_stopped

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--model-dir', type=Path, default=HERE / 'model')
    parser.add_argument('--db', type=Path, default=HERE / 'runtime/jobs.sqlite3')
    args = parser.parse_args()
    predictor = SignFeaturePredictor(args.model_dir)
    # 포트를 먼저 확보해, 이미 실행 중인 서버의 작업을 실패로 바꾸지 않습니다.
    server = JobServer(args.port)
    try:
        store = SqliteJobStore(args.db)
        server.service = LocalJobService(store, predictor)
    except Exception:
        server.server_close()
        raise
    print(f'로컬 비동기 작업 API: http://127.0.0.1:{server.server_port}', flush=True)
    print('작업 저장소:', store.path.resolve(), flush=True)
    print('이 창은 유지하세요. 종료: Ctrl+C / Kafka·MongoDB·AWS 연결 전 시제품', flush=True)
    serve_until_stopped(server, server.service.close)


if __name__ == '__main__':
    main()
