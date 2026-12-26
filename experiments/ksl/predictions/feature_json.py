"""카메라 없이, 저장한 전처리 특징만으로 예측을 다시 해 봅니다."""
from dataclasses import dataclass
from pathlib import Path
import uuid

from ..common.files import read_json, sha256_file, write_json
from ..common.folders import latest, new_run_folder, resolve_saved_path
from ..models.predictor import SignFeaturePredictor, feature_request, load_base_features, saved_base_features
from ..models.variants import latest_experiment
from ..models.versions import BASE_V2, LOCAL_VARIANT


@dataclass(frozen=True)
class Replay:
    """예측할 요청과, 그 요청이 나온 비교 기록(있을 때만)입니다."""
    request: dict
    comparison: dict = None
    path: Path = None


def latest_cold_comparison(data_root):
    """저장된 v2 춥다 비교 중 가장 최근 것을 찾습니다."""
    def cold(path):
        record = read_json(path)
        return record.get('actual_class_user_supplied') == 'cold' and record.get('hand_assignment_version') == 'v2'
    paths = (data_root / 'new_video_predictions').glob('*/feature_comparison_*.json')
    return latest((path for path in paths if cold(path)), '저장된 v2 춥다 비교 결과가 없습니다.').resolve()


def replay_from_comparison(path):
    """비교 기록에 쓴 특징 파일이 그대로인지 확인하고 요청을 다시 만듭니다."""
    comparison = read_json(path)
    if comparison.get('base_preprocessing_version') != BASE_V2:
        raise ValueError('v2 전처리 비교 결과를 사용하세요.')
    features_path = saved_base_features(comparison)
    if sha256_file(features_path) != comparison['source_features_sha256']:
        raise ValueError('기존 특징 파일이 변경됐습니다.')
    return Replay(feature_request(str(uuid.uuid4()), load_base_features(features_path)), comparison, path)


def find_model(replay, model_dir, data_root):
    """지정한 모델, 비교에 쓴 모델, 가장 최근 분리 모델 순서로 고릅니다."""
    if model_dir:
        return model_dir
    if replay.comparison:
        return resolve_saved_path(replay.comparison['experimental']['model_folder'])
    folder = data_root / 'assignment_v2_feature_experiments'
    return latest_experiment(folder, '사용할 v2 분리 모델이 없습니다.').parent / LOCAL_VARIANT


def _verification(replay, engine, output):
    path = replay.path
    return {'purpose': '카메라·영상 추론 없이 전처리 특징 JSON과 저장 모델 연결 재현. 정확도 평가가 아님.',
            'reference_comparison': None if path is None else str(path),
            'reference_sha256': None if path is None else sha256_file(path),
            'reference_candidate_matched': None if replay.comparison is None else True,
            'request_sha256': sha256_file(output / 'request.json'),
            'response_sha256': sha256_file(output / 'response.json'),
            'model_folder': str(engine.model_dir), 'training': False, 'network_server_started': False,
            'interface_status': '전처리와 추론 사이의 내부 입출력 초안. 앱 업로드 규약 확정 전.'}


def run(replay, model_dir, output_root):
    """예측하고, 비교 기록이 있으면 그때와 같은 후보인지 확인한 뒤 새 폴더에 저장합니다."""
    engine = SignFeaturePredictor(model_dir)
    previous = replay.comparison['experimental'] if replay.comparison else None
    if previous and engine.model_hash != previous['model_sha256']:
        raise ValueError('원래 비교에 사용한 모델과 다릅니다.')
    response = engine.predict(replay.request)
    if previous and response['candidate']['class_id'] != previous['candidate']:
        raise ValueError('기존 예측 재현 실패')
    output = new_run_folder(output_root)
    for name, value in (('request.json', replay.request), ('response.json', response)):
        write_json(output / name, value)
        if read_json(output / name) != value:
            raise ValueError('JSON 저장 후 재읽기 불일치')
    write_json(output / 'verification.json', _verification(replay, engine, output), allow_nan=True)
    return response, output
