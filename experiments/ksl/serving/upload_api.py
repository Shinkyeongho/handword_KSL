"""영상 업로드 API입니다. 파일 검사와 저장만 하고 인식 작업은 접수하지 않습니다."""
from ..jobs.errors import ApiError

FORM_TYPE = 'multipart/form-data'
FORM_SCHEMA = {'requestBody': {'required': True, 'content': {FORM_TYPE: {'schema': {
    'type': 'object', 'required': ['video'], 'properties': {'video': {'type': 'string', 'format': 'binary'}}}}}}}


def http_error(error, with_message=True):
    """ApiError를 FastAPI 오류로 바꿉니다."""
    from fastapi import HTTPException
    detail = {'code': error.code, 'message': error.message} if with_message else {'code': error.code}
    return HTTPException(error.status, detail=detail)


def _open_form(request):
    """파일 하나만 받는 multipart 양식을 엽니다. 다른 필드가 더 있으면 FastAPI가 거부합니다."""
    if request.headers.get('content-type', '').split(';', 1)[0].lower() != FORM_TYPE:
        raise ApiError(415, 'MULTIPART_REQUIRED', 'multipart/form-data로 보내세요.')
    return request.form(max_files=1, max_fields=0, max_part_size=1024)


def _only_video(form):
    from starlette.datastructures import UploadFile
    parts = form.multi_items()
    if len(parts) != 1 or parts[0][0] != 'video' or not isinstance(parts[0][1], UploadFile):
        raise ApiError(422, 'VIDEO_FIELD_REQUIRED', 'video 필드에 영상 파일 한 개를 보내세요.')
    return parts[0][1]


def health(limits):
    return {'status': 'ready', 'stage': 'upload-only', 'job_submission_supported': False,
            'limits': {'max_file_bytes': limits.max_file_bytes, 'max_request_bytes': limits.max_request_bytes,
                       'max_seconds': limits.max_seconds, 'max_long_side': limits.max_side,
                       'max_frames': limits.max_frames}}


def create_app(store):
    """store는 VideoStore처럼 store, get, limits를 가진 저장소입니다."""
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse
    from starlette.concurrency import run_in_threadpool
    from starlette.middleware.body_limit import RequestBodyLimitMiddleware

    app = FastAPI(title='로컬 영상 업로드 검사 API', version='0.1.0',
                  description='파일 저장 단계만 제공합니다. HTTP 201은 인식 완료가 아닙니다.')
    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=store.limits.max_request_bytes)

    @app.get('/health', name='health')
    def show_health():
        return health(store.limits)

    @app.post('/v1/videos', status_code=201, openapi_extra=FORM_SCHEMA)
    async def upload(request: Request):
        try:
            async with _open_form(request) as form:
                video = _only_video(form)
                return await run_in_threadpool(store.store, video.file, video.filename)
        except ApiError as error:
            raise http_error(error) from error

    @app.get('/v1/videos/{file_id}')
    def metadata(file_id: str):
        return _stored(store, file_id)[0]

    @app.get('/v1/videos/{file_id}/content')
    def content(file_id: str):
        return FileResponse(_stored(store, file_id)[1], media_type='video/mp4', filename=file_id + '.mp4')
    return app


def _stored(store, file_id):
    try:
        return store.get(file_id)
    except ApiError as error:
        raise http_error(error) from error
