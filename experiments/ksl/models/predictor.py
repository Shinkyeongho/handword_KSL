"""전처리가 끝난 특징 요청을 받아 단어 후보를 돌려주는 예측기입니다. 앱·서버·명령이 함께 씁니다."""
from pathlib import Path
import time

from ..common.arrays import load_arrays
from ..common.files import read_json
from ..common.folders import resolve_saved_path
from ..features.hand_local import transform
from ..features.model_input import BASE_SHAPE, XY_VALUES, missing_hands
from ..features.resample import MODEL_FRAMES
from ..landmarks import HAND_JOINTS
from ..vocabulary import display_name
from .code_identity import matches_transform
from .knn import KnnModel, model_hash
from .versions import BASE_V2, INPUT_KIND, LOCAL_VALUES, LOCAL_VARIANT, REQUEST_VERSION, RESPONSE_VERSION

NOTES = ['확률 보정된 신뢰도는 없어 confidence는 null이다. 이웃 투표 비율은 정답 확률이 아니다.',
         '원시 영상·좌표 추출·네트워크 지연은 이 시간 측정에 포함하지 않는다.',
         '8개 임시 클래스 모델이며 자다 변형의 최종 지원 정책은 보류 상태다.']


def feature_request(request_id, base):
    """모델 입력 배열을 앱·서버가 주고받는 요청 형식으로 감쌉니다."""
    return {'schema_version': REQUEST_VERSION, 'request_id': request_id, 'preprocessing_version': BASE_V2,
            'input_kind': INPUT_KIND, 'features': base.tolist()}


def saved_base_features(comparison):
    """비교 기록이 가리키는 예측 결과 옆의 특징 파일 경로입니다."""
    return resolve_saved_path(comparison['source_prediction']).parent / 'input_features.npz'


class SignFeaturePredictor:
    """서버를 시작할 때 한 번 만들고, 요청마다 predict를 부릅니다."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir).resolve()
        self.spec = read_json(self.model_dir / 'preprocessing.json')
        if self.spec.get('base_preprocessing_version') != BASE_V2 or self.spec.get('feature_variant') != LOCAL_VARIANT:
            raise ValueError('새 배정 규칙의 손 모양·위치 분리 모델이 필요합니다.')
        if not matches_transform(self.spec['transform_script_sha256']):
            raise ValueError('모델 생성 당시와 특징 변환 코드가 다릅니다.')
        self.model_hash = model_hash(self.model_dir)
        self.model = KnnModel.load(self.model_dir)
        self._check_model()

    @property
    def classes(self):
        return self.model.classes

    @property
    def k(self):
        return self.model.k

    def _check_model(self):
        import numpy as np
        x, y, classes = self.model.train_x, self.model.train_y, self.classes
        if classes != self.spec['class_names'] or len(set(classes)) != len(classes):
            raise ValueError('클래스 구성이 다릅니다.')
        if x.ndim != 2 or x.shape[1] != MODEL_FRAMES * LOCAL_VALUES or len(y) != len(x):
            raise ValueError('모델 입력 크기가 올바르지 않습니다.')
        if not np.isfinite(x).all() or not np.isin(y, np.arange(len(classes))).all() or not 1 <= self.k <= len(y):
            raise ValueError('모델 수치·라벨·k가 올바르지 않습니다.')

    def predict(self, request):
        """요청을 검사하고 단어 후보, 이웃 투표 비율, 입력 품질을 돌려줍니다."""
        started = time.perf_counter()
        request_id, base = self._checked_request(request)
        transformed = transform(base, LOCAL_VARIANT)
        mask = base[:, XY_VALUES:].astype(bool)
        if not mask[:, :2 * HAND_JOINTS].any():
            raise ValueError('선택된30프레임에 사용 가능한 손 좌표가 없습니다.')
        label, votes = self.model.predict_one(transformed)
        left, right = missing_hands(mask)
        return {'schema_version': RESPONSE_VERSION, 'request_id': request_id,
                'status': 'experimental_candidate',
                'candidate': {'class_id': label, 'display_name': display_name(label)},
                'confidence': None, 'neighbor_vote_fraction': votes, 'unknown_rejection_supported': False,
                'model': {'sha256': self.model_hash, 'k': self.k, 'variant': LOCAL_VARIANT},
                'quality': {'frames': MODEL_FRAMES, 'left_hand_unavailable': left, 'right_hand_unavailable': right},
                'feature_inference_ms': (time.perf_counter() - started) * 1000, 'notes': NOTES}

    @staticmethod
    def _checked_request(request):
        import numpy as np
        if not isinstance(request, dict) or request.get('schema_version') != REQUEST_VERSION:
            raise ValueError('실험용 요청 버전이 다릅니다.')
        request_id = request.get('request_id')
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError('request_id가 필요합니다.')
        if request.get('preprocessing_version') != BASE_V2 or request.get('input_kind') != INPUT_KIND:
            raise ValueError('전처리 버전 또는 입력 의미가 다릅니다. 원시 XYZ177개를 넣으면 안 됩니다.')
        values = np.asarray(request.get('features'))
        if values.shape != BASE_SHAPE or values.dtype.kind not in 'fiu':
            raise ValueError('features는 숫자로 된 (30,177) 배열이어야 합니다.')
        return request_id, values.astype(np.float32)


def load_base_features(path):
    return load_arrays(path)['X']
