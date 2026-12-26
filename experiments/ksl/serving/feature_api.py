"""전처리가 끝난 특징을 받아 단어 후보를 돌려주는 API입니다."""
from contextlib import asynccontextmanager
import logging

from ..models.predictor import SignFeaturePredictor
from ..models.variants import latest_experiment
from ..models.versions import BASE_V2, LOCAL_VARIANT, REQUEST_VERSION


def find_model(data_root):
    folder = data_root / 'assignment_v2_feature_experiments'
    return latest_experiment(folder, '새 배정 규칙의 분리 모델을 찾을 수 없습니다.').parent / LOCAL_VARIANT


def _ready_predictor(app):
    from fastapi import HTTPException
    if app.state.predictor is None:
        raise HTTPException(503, detail={'code': 'MODEL_NOT_READY', 'message': '모델이 준비되지 않았습니다.'})
    return app.state.predictor


def _predict(predictor, payload):
    """입력이 잘못되면 422, 그 밖의 오류는 500으로 알립니다."""
    from fastapi import HTTPException
    try:
        return predictor.predict(payload)
    except (ValueError, TypeError, OverflowError) as error:
        raise HTTPException(422, detail={'code': 'INVALID_FEATURE_INPUT', 'message': str(error)}) from error
    except Exception as error:
        logging.exception('특징 추론 중 내부 오류')
        raise HTTPException(500, detail={'code': 'INFERENCE_FAILED',
                                         'message': '모델 추론 중 내부 오류가 발생했습니다.'}) from error


def create_app(model_dir, make_predictor=SignFeaturePredictor):
    """서버가 시작될 때 예측기를 만듭니다. 다른 예측기로 시험하려면 make_predictor를 바꿉니다."""
    import fastapi

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = make_predictor(model_dir)
        try:
            yield
        finally:
            app.state.predictor = None

    app = fastapi.FastAPI(
        title='수어 특징 추론 실험 API', version='0.1.0', lifespan=lifespan,
        description='전처리된 XY118개와 마스크59개를 입력하는 내부 시제품. 원시 영상·XYZ 업로드 API가 아닙니다.')

    @app.get('/health')
    def health():
        predictor = _ready_predictor(app)
        return {'status': 'ready', 'model_sha256': predictor.model_hash, 'k': predictor.k,
                'class_count': len(predictor.classes), 'preprocessing_version': BASE_V2,
                'request_schema_version': REQUEST_VERSION, 'interface_status': 'experimental_internal',
                'fastapi_version': fastapi.__version__, 'unknown_rejection_supported': False,
                'sleep_label_policy': 'pending'}

    @app.post('/v1/experimental/predict')
    def infer(payload: dict = fastapi.Body(...)):
        """request.json과 같은 형식의 (30,177) 전처리 특징을 전송합니다."""
        return _predict(_ready_predictor(app), payload)

    return app
