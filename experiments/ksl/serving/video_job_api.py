"""영상 업로드 API에 작업 접수와 조회를 더한 API입니다."""
from contextlib import asynccontextmanager

from ..common.names import topics
from ..jobs.errors import ApiError
from .upload_api import create_app as create_upload_app, http_error

HEALTH_NOTE = 'MongoDB 연결 확인. 워커·Kafka 처리 성공은 통합 검사로 확인합니다.'


def create_app(service, store, database, prefix):
    """service가 접수와 조회를, store가 영상 파일을 맡습니다. 서버가 켜져 있는 동안 이벤트를 발행합니다."""
    from starlette.concurrency import run_in_threadpool

    @asynccontextmanager
    async def lifespan(app):
        service.publisher.start()
        try:
            yield
        finally:
            await run_in_threadpool(service.close)

    app = create_upload_app(store)
    app.router.lifespan_context = lifespan
    _add_job_routes(app, service)

    @app.get('/job-health')
    def job_health():
        try:
            service.check_storage()
        except ApiError as error:
            raise http_error(error, with_message=False) from error
        return {'status': 'ready', 'stage': 'video-jobs', 'database': database, 'topics': topics(prefix),
                'pipeline_sha256': service.predictor.pipeline_hash, 'model_sha256': service.predictor.model_hash,
                'note': HEALTH_NOTE}
    return app


def _add_job_routes(app, service):
    """작업을 접수하는 주소와 조회하는 주소를 더합니다."""
    from fastapi import HTTPException, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    @app.post('/v1/video-jobs', status_code=202)
    async def submit(request: Request):
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(422, detail={'code': 'INVALID_JSON'})
        try:
            row, reused = await run_in_threadpool(service.submit, payload)
        except ApiError as error:
            raise http_error(error) from error
        return JSONResponse({**row, 'reused': reused}, status_code=200 if reused else 202)

    @app.get('/v1/video-jobs/{sequence_id}')
    def get(sequence_id: str):
        try:
            return service.get(sequence_id)
        except ApiError as error:
            raise http_error(error) from error
