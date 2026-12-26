"""로컬 단일 API·단일 워커용 영상 비동기 처리. 기존 특징 API와 별도 DB·토픽 사용."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.common.folders import VIDEO_PIPELINE, VIDEO_UPLOAD
from ksl.common.mongo import connect
from ksl.common.names import LOCAL_BROKER, check_database, check_prefix, topics
from ksl.jobs.events import init_topics
from ksl.jobs.pipelines import VIDEO_DATABASE, VIDEO_PREFIX, video_service, video_worker
from ksl.jobs.video_predictor import VideoPredictor
from ksl.serving.video_job_api import create_app
from ksl.uploads.store import VideoStore

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['init', 'api', 'worker'])
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--broker', default=LOCAL_BROKER)
    parser.add_argument('--database', default=VIDEO_DATABASE)
    parser.add_argument('--prefix', default=VIDEO_PREFIX)
    parser.add_argument('--storage', type=Path, default=VIDEO_UPLOAD / 'storage')
    parser.add_argument('--pipeline-dir', type=Path, default=VIDEO_PIPELINE)
    parser.add_argument('--results', type=Path, default=HERE / 'processing_results')
    args = parser.parse_args()
    check_database(args.database)
    check_prefix(args.prefix)
    if args.role == 'init':
        init_topics(args.broker, args.prefix)
        print('영상 토픽 준비:', topics(args.prefix))
        return
    store = VideoStore(args.storage)
    predictor = VideoPredictor(args.pipeline_dir, store, args.results, load_engine=args.role == 'worker')
    client = connect(socketTimeoutMS=10000)
    client.admin.command('ping')
    places = (args.database, args.prefix, args.broker)
    if args.role == 'worker':
        print('영상 워커 실행 / 단일 워커 전용 / 종료 Ctrl+C', flush=True)
        video_worker(client, predictor, *places).run()
        return
    app = create_app(video_service(client, predictor, *places), store, args.database, args.prefix)
    import uvicorn
    print('영상 작업 API:', f'http://127.0.0.1:{args.port}', '/ 저장소:', store.root, flush=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port, limit_concurrency=8)


if __name__ == '__main__':
    main()
