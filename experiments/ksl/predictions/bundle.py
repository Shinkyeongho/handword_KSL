"""원시 좌표, 전처리, 두 모델의 입력과 예측을 JSON 하나에 모읍니다. 앱·서버의 확정 형식은 아닙니다."""
from datetime import datetime, timezone
import math
from pathlib import Path

from ..common.arrays import load_arrays
from ..common.files import create_json, read_json, sha256_file
from ..common.folders import resolve_saved_path, stamp
from ..features.hand_local import transform
from ..features.model_input import BASE_SHAPE, join_features
from ..features.resample import MODEL_FRAMES
from ..landmarks import JOINTS, finite_joints
from ..models.code_identity import TRANSFORM_FILE, matches_transform
from ..models.knn import model_hash
from .comparison import run_model


def json_safe(value):
    """배열을 목록으로, NaN과 무한대를 null로 바꿉니다."""
    import numpy as np
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class BundleSources:
    """비교 기록에서 출발해 예측, 특징, 원시 손, 영상, 모델을 찾고 서로 맞는지 확인합니다."""

    def __init__(self, comparison_path):
        self.comparison_path = comparison_path.resolve()
        self.comparison = read_json(self.comparison_path)
        self.prediction_path = resolve_saved_path(self.comparison['source_prediction']).resolve()
        self.prediction = read_json(self.prediction_path)
        self.features_path = self.prediction_path.parent / 'input_features.npz'
        self.raw_path = self.prediction_path.parent / 'raw_hands.json'
        self.raw = read_json(self.raw_path)
        self.video = resolve_saved_path(self.comparison['video']).resolve()
        self._check_hashes()
        self.arrays = load_arrays(self.features_path)
        self._check_arrays()
        self.selected = (self.arrays['source_frame_indices'] + 1).tolist()
        self._check_frames()
        self.model_folder = resolve_saved_path(self.comparison['experimental']['model_folder'])
        self.spec = read_json(self.model_folder / 'preprocessing.json')
        if not matches_transform(self.spec['transform_script_sha256']):
            raise ValueError('특징 변환 코드가 모델 생성 당시와 다릅니다.')
        self.base = self.arrays['X']
        self.transformed = transform(self.base, self.spec['feature_variant'])
        self._check_predictions()

    def _check_hashes(self):
        comparison, video_hash = self.comparison, self.comparison['video_sha256']
        if sha256_file(self.prediction_path) != comparison['source_prediction_sha256'] \
                or sha256_file(self.features_path) != comparison['source_features_sha256']:
            raise ValueError('원래 예측 기록 또는 특징 파일이 변경됐습니다.')
        if not (sha256_file(self.video) == self.raw['video_sha256'] == self.prediction['video_sha256'] == video_hash):
            raise ValueError('원본 영상의 연결 정보가 일치하지 않습니다.')

    def _check_arrays(self):
        import numpy as np
        base, xy, mask = (self.arrays[name] for name in ('X', 'normalized_xy', 'joint_mask'))
        if base.shape != BASE_SHAPE or xy.shape != (MODEL_FRAMES, JOINTS, 2) or mask.shape != (MODEL_FRAMES, JOINTS):
            raise ValueError('입력 배열 크기가 다릅니다.')
        if not np.array_equal(mask, finite_joints(xy)) or not np.isnan(xy[~mask]).all():
            raise ValueError('좌표와 미검출 마스크가 다릅니다.')
        if not np.array_equal(base, join_features(np.where(mask[..., None], xy, 0), mask)):
            raise ValueError('기존 모델 입력과 정규화 좌표·마스크가 다릅니다.')

    def _check_frames(self):
        frames, selected = self.raw['frames'], self.selected
        if selected != self.comparison.get('selected_source_frames_1based', selected):
            raise ValueError('선택 프레임 번호가 다릅니다.')
        if [frame['frame_number'] for frame in frames] != list(range(1, len(frames) + 1)):
            raise ValueError('원시 프레임 순서가 올바르지 않습니다.')
        if selected[0] < 1 or selected[-1] > len(frames):
            raise ValueError('선택 프레임이 원시 영상 범위를 벗어납니다.')

    def _check_predictions(self):
        """두 모델을 다시 실행해 기록과 같은 후보가 나오는지 확인합니다."""
        for name, features in (('original', self.base), ('experimental', self.transformed)):
            recorded = self.comparison[name]
            folder = resolve_saved_path(recorded['model_folder'])
            if model_hash(folder) != recorded['model_sha256']:
                raise ValueError(f'{name} 모델이 변경됐습니다.')
            replay = run_model(folder, features, self.spec['class_names'])
            if replay['candidate'] != recorded['candidate'] or replay['k'] != recorded['k']:
                raise ValueError(f'{name} 예측 재현 실패')

    def provenance(self):
        paths = (self.comparison_path, self.prediction_path, self.features_path, self.raw_path,
                 self.model_folder / 'preprocessing.json', TRANSFORM_FILE)
        return {str(path): sha256_file(path) for path in paths}

    def capture_metadata(self):
        path = self.video.with_suffix('.json')
        return read_json(path) if path.is_file() else None


def _raw_section(raw):
    return {'scope': '원본 전체 영상의 원시 손 검출. 상체 원시 XYZ는 포함하지 않음.',
            'coordinate_space': 'MediaPipe 이미지 기준 손 XYZ. xy는 영상 크기로 정규화된 값, z는 손별 깊이 기준. '
                                '공통 미터 단위 3D 좌표가 아님.',
            'identity_note': 'detection_index는 프레임별 검출 순서. 영구적인 왼손·오른손 ID가 아님.',
            'fps': raw['fps'], 'summary': raw['summary'], 'frames': raw['frames']}


def _selection_section(sources):
    arrays = sources.arrays
    return {'frame_numbering': '원본 번호는 1부터 시작. requested_frame_interval의 끝 번호 포함.',
            'requested_frame_interval_1based': sources.comparison.get('requested_frame_interval_1based'),
            'interval_seconds': sources.prediction['interval_seconds'], 'seconds_interval_rule': '시작 이상, 끝 미만',
            'selected_source_frames_1based': sources.selected, 'selected_times_seconds': arrays['timestamps_seconds'],
            'selected_input_row_indices': arrays['selected_input_row_indices'],
            'selected_word_row_indices': arrays['selected_word_row_indices']}


def _preprocessed_section(arrays):
    return {'joint_order': '왼손21점, 오른손21점, MediaPipe Pose 0~16번. 좌우 배정은 실험 규칙에 의존.',
            'shape': [MODEL_FRAMES, JOINTS, 2], 'coordinates': '어깨 중심·어깨너비로 정규화한 XY. 미검출은 null.',
            'normalized_xy': arrays['normalized_xy'], 'joint_mask': arrays['joint_mask'],
            'normalizable_frame': arrays['normalizable_frame'],
            'mask_note': '유한한 좌표의 사용 가능 여부. 해부학적 위치 정확도를 보장하지 않음.'}


def _inputs_section(sources):
    base, transformed, spec = sources.base, sources.transformed, sources.spec
    return {'original': {'shape': list(base.shape), 'layout': '앞118개 정규화 XY, 뒤59개 검출 마스크. 미검출 XY는0.',
                         'values': base},
            'experimental': {'shape': list(transformed.shape), 'feature_variant': spec['feature_variant'],
                             'layout': spec['layout'], 'values': transformed}}


def build_bundle(sources):
    comparison = sources.comparison
    return json_safe({
        'schema_version': 'sign-recognition-experiment-bundle-v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': '원시 검출·전처리·모델 입력·예측을 함께 확인하는 로컬 실험 기록. 앱·서버의 확정 인터페이스가 아님.',
        'source': {'video': str(sources.video), 'video_sha256': comparison['video_sha256'],
                   'capture_metadata': sources.capture_metadata()},
        'raw_hand_tracking': _raw_section(sources.raw), 'selection': _selection_section(sources),
        'preprocessed': _preprocessed_section(sources.arrays), 'model_inputs': _inputs_section(sources),
        'predictions': {'actual_class_user_supplied': comparison['actual_class_user_supplied'],
                        'original': comparison['original'], 'experimental': comparison['experimental'],
                        'vote_note': 'neighbor_vote_fraction은 이웃 투표 비율이며 정답 확률이 아님.'},
        'quality': comparison['quality'], 'provenance_sha256': sources.provenance(),
        'validation': {'source_hashes_checked': True, 'both_model_predictions_replayed': True},
        'limitations': ['원본 전체의 원시 손 좌표와 선택30프레임의 정규화 좌표는 서로 다른 범위이다.',
                        '상체 전체 원시 XYZ와 전체 프레임의 고정 좌우 배정 이력은 현재 예측 도구에 저장되지 않아 이 파일에서도 복원하지 않음.',
                        'z는 원시 손 좌표에만 포함. 현재 두 모델은 XY 기반이며 z를 사용하지 않음.',
                        '기타 동작 거부·자동 구간 검출·일반화 성능 보장은 없음.'],
        'training': False, 'external_upload': False})


def save_bundle(comparison_path, folder):
    """JSON을 저장하고, 다시 읽은 값이 배열의 정밀도까지 같은지 확인합니다."""
    import numpy as np
    sources = BundleSources(comparison_path)
    bundle = build_bundle(sources)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{Path(bundle['source']['video']).stem}_{stamp()}_bundle.json"
    create_json(output, bundle)
    saved = read_json(output)
    for name, expected in (('original', sources.base), ('experimental', sources.transformed)):
        if not np.array_equal(np.asarray(saved['model_inputs'][name]['values'], dtype=np.float32), expected):
            raise ValueError('모델 입력 재읽기 불일치')
    xy = np.asarray(saved['preprocessed']['normalized_xy'], dtype=np.float32)
    if not np.array_equal(xy, sources.arrays['normalized_xy'], equal_nan=True):
        raise ValueError('미검출 null 변환 재읽기 불일치')
    if saved != bundle:
        raise ValueError('통합 JSON 재읽기 불일치')
    return bundle, output
