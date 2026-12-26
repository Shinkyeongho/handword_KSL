"""Kafka로 연결된 작업 서비스와 워커를 조립합니다. 특징용과 영상용은 여기서 고르는 부품만 다릅니다."""
from .outbox import OutboxPublisher
from .queued_service import JOBS, QueuedJobService
from .requests import SHORT_KEY_MESSAGE, FeatureRequestReader
from .video_predictor import VERSION
from .video_requests import VideoRequestReader
from .worker import FeatureWorker, VideoWorker, request_consumer

FEATURE_DATABASE = 'ksl_demo_kafka_jobs_v1'
FEATURE_PREFIX = 'ksl.recognition'
VIDEO_DATABASE = 'ksl_demo_video_jobs_v1'
VIDEO_PREFIX = 'ksl.video.recognition'


def _publisher(client, database, prefix, broker):
    return OutboxPublisher(client[database][JOBS], broker, prefix)


def feature_service(client, predictor, database, prefix, broker):
    return QueuedJobService(client, predictor, FeatureRequestReader(SHORT_KEY_MESSAGE),
                            _publisher(client, database, prefix, broker), database,
                            '미완료 작업이 많습니다. 잠시 후 재시도하세요.')


def video_service(client, predictor, database, prefix, broker):
    reader = VideoRequestReader(predictor.store, VERSION, predictor.pipeline_hash)
    return QueuedJobService(client, predictor, reader, _publisher(client, database, prefix, broker), database,
                            '미완료 작업이 많습니다.')


def feature_worker(client, predictor, database, prefix, broker):
    return FeatureWorker(client, predictor, request_consumer(broker, prefix), database)


def video_worker(client, predictor, database, prefix, broker):
    return VideoWorker(client, predictor, request_consumer(broker, prefix), database)
