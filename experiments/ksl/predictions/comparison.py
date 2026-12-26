"""같은 영상의 같은 좌표로 기본 XY 모델과 손 모양·위치 분리 모델의 후보를 비교합니다."""
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import sys

from ..common.arrays import load_arrays
from ..common.commands import utf8_environment
from ..common.files import read_json, sha256_file, write_json
from ..common.folders import CODE, resolve_saved_path, stamp
from ..features.hand_local import transform
from ..features.resample import MODEL_FRAMES
from ..models.code_identity import matches_assignment, matches_transform
from ..models.knn import KnnModel, flatten, model_hash
from ..models.variants import latest_experiment
from ..models.versions import BASE_VERSIONS, LOCAL_VALUES, LOCAL_VARIANT
from ..review.gesture import SCHEMA as SELECTION_SCHEMA
from ..vision.video import opened, video_info

LIMITATIONS = ['두 모델은 같은 입력 좌표를 사용하지만 특징 구성과 선택된 k가 다름.',
               '일회 비교 결과는 실사용 정확도 측정이 아님. 기타 동작 거부 기능 없음.',
               '기존에 분석한 커피 영상의 재사용 결과는 독립 검증이 아님.']


def frame_interval_seconds(first, last, fps, total):
    """1부터 세는 시작·끝(포함) 프레임을 시작 이상, 끝 미만의 초로 바꿉니다."""
    if not math.isfinite(fps) or fps <= 0 or not 1 <= first <= last <= total:
        raise ValueError('시작·끝은 영상 안의 프레임 번호여야 합니다. 번호는 1부터 시작하고 끝 프레임도 포함합니다.')
    return (first - 1) / fps, last / fps


def run_model(folder, features, classes):
    """저장한 모델 하나의 후보와 k, 이웃 투표 비율을 구합니다."""
    import numpy as np
    model = KnnModel.load(folder)
    if model.classes != classes or model.train_x.ndim != 2 \
            or model.train_x.shape[1] != flatten(features[None]).shape[1] or not np.isfinite(model.train_x).all():
        raise ValueError('모델의 클래스·특징 크기·수치가 다릅니다.')
    candidate, votes = model.predict_one(features)
    return {'candidate': candidate, 'k': model.k, 'neighbor_vote_fraction': votes,
            'features_per_frame': features.shape[-1], 'model_folder': str(folder.resolve()),
            'model_sha256': model_hash(folder)}


@dataclass(frozen=True)
class Interval:
    """사용자가 정한 동작 구간입니다. 화면에서 저장한 기록이면 selection과 path가 함께 있습니다."""
    first: int = None
    last: int = None
    selection: dict = None
    path: Path = None

    @classmethod
    def from_selection(cls, path):
        selection = read_json(path)
        if selection.get('schema_version') != SELECTION_SCHEMA:
            raise ValueError('지원하지 않는 동작 구간 형식입니다.')
        return cls(*selection['frame_interval_1based'], selection, path)

    @property
    def given(self):
        return self.first is not None

    def selected_video(self):
        """구간을 고를 때와 같은 영상인지 확인합니다."""
        video = resolve_saved_path(self.selection['video']).resolve()
        if sha256_file(video) != self.selection['video_sha256']:
            raise ValueError('구간 선택 시점과 원본 영상이 다릅니다.')
        return video

    def arguments(self, video):
        """예측 명령에 넘길 시작·끝 시각 인자입니다."""
        if not self.given:
            return []
        with opened(video, '영상 프레임 정보를 읽을 수 없습니다.') as capture:
            info = video_info(capture)
        if self.selection is not None and (info.frames != self.selection['video_frames']
                                           or abs(info.fps - self.selection['fps']) > 1e-5):
            raise ValueError('선택 기록과 영상의 프레임 수·FPS가 다릅니다.')
        start, end = frame_interval_seconds(self.first, self.last, info.fps, info.frames)
        print(f'사용자가 지정한 동작 구간: {self.first}~{self.last}번, 총 {self.last - self.first + 1}프레임', flush=True)
        return ['--start-seconds', repr(start), '--end-seconds', repr(end)]


class ModelPair:
    """비교할 두 모델의 폴더와 설명입니다. 손 배정 버전(v1, v2)에 따라 짝이 달라집니다."""

    def __init__(self, data_root, version, model_dir=None):
        self.version = version
        self.base_version = BASE_VERSIONS[version]
        self.experiment_path = None
        if model_dir:
            self.experimental = model_dir.resolve()
        else:
            folder = 'assignment_v2_feature_experiments' if version == 'v2' else 'feature_experiments'
            self.experiment_path = latest_experiment(data_root / folder, '먼저 특징 비교 실험을 완료하세요.')
            self.experimental = self.experiment_path.parent / LOCAL_VARIANT
        self.spec = read_json(self.experimental / 'preprocessing.json')
        if self.spec.get('feature_variant') != LOCAL_VARIANT \
                or self.spec.get('base_preprocessing_version') != self.base_version:
            raise ValueError('이 비교 도구는 손 모양과 손 위치를 보존한 183개 특징 실험 모델을 사용합니다.')
        if not matches_transform(self.spec['transform_script_sha256']):
            raise ValueError('실험 모델 생성 당시와 특징 변환 코드가 다릅니다.')
        self.original = self.experimental.parent / 'original' if version == 'v2' else data_root / 'mediapipe_knn_v1'
        if version == 'v2':
            self._check_original()

    def _check_original(self):
        spec = read_json(self.original / 'preprocessing.json')
        if spec.get('feature_variant') != 'original' or spec.get('base_preprocessing_version') != self.base_version:
            raise ValueError('새 배정 규칙의 기본 XY 모델을 찾을 수 없습니다.')
        if not all(matches_assignment(s['assignment_script_sha256']) for s in (self.spec, spec)):
            raise ValueError('두 모델과 현재 손 배정 코드의 버전이 다릅니다.')

    def run(self, base):
        """같은 입력을 두 모델에 넣은 결과입니다."""
        transformed = transform(base, LOCAL_VARIANT)
        if transformed.shape != (MODEL_FRAMES, LOCAL_VALUES):
            raise ValueError('분리 특징 크기가 올바르지 않습니다.')
        classes = self.spec['class_names']
        return run_model(self.original, base, classes), run_model(self.experimental, transformed, classes)

    def seen_before(self, video_hash):
        """특징을 설계할 때 이미 본 영상이면 참입니다. 기록이 없으면 None입니다."""
        identity = read_json(self.experiment_path).get('probe_identity') if self.experiment_path else None
        if not identity or not resolve_saved_path(identity['report']).is_file():
            return None
        return read_json(resolve_saved_path(identity['report']))['video_sha256'] == video_hash


def predict_in_child(video, arguments):
    """좌표 추출과 예측 명령을 실행하며 출력을 그대로 보여 주고, 예측 기록의 경로를 돌려줍니다."""
    script = CODE / 'predict_mediapipe_video.py'
    command = [sys.executable, '-X', 'utf8', str(script), '--video', str(video), *arguments]
    paths = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                          errors='replace', env=utf8_environment(PYTHONUTF8='1')) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            if line.startswith('결과:'):
                paths.append(line[len('결과:'):].strip())
        code = process.wait()
    if code or len(paths) != 1:
        raise RuntimeError('기존 좌표 추출·예측 단계가 실패했습니다. 위 오류를 확인하세요.')
    return Path(paths[0]).resolve()


def compare(models, report_path, interval, truth=None, output_dir=None):
    """예측 기록의 입력을 두 모델에 넣어 비교하고 (비교 기록, 저장 경로)를 돌려줍니다."""
    prediction = read_json(report_path)
    if prediction['preprocessing_version'] != models.base_version:
        raise ValueError('입력 기본 전처리 버전 불일치')
    input_path = report_path.parent / 'input_features.npz'
    data = load_arrays(input_path)
    frames = (data['source_frame_indices'] + 1).tolist()
    if interval.given and (frames[0] != interval.first or frames[-1] != interval.last):
        raise ValueError('선택된 시작·끝 프레임이 요청과 다릅니다. 구간 시각 대응을 확인하세요.')
    original, experimental = models.run(data['X'])
    if original['model_sha256'] != prediction['model_sha256'] or original['candidate'] != prediction['candidate']:
        raise ValueError('기존 모델 또는 예측 기록이 달라졌습니다.')
    record = {
        'video': prediction['video'], 'video_sha256': prediction['video_sha256'],
        'source_prediction': str(report_path), 'source_prediction_sha256': sha256_file(report_path),
        'source_features_sha256': sha256_file(input_path), 'actual_class_user_supplied': truth,
        'original': original, 'experimental': experimental, 'same_base_input': True,
        'known_feature_design_probe': models.seen_before(prediction['video_sha256']),
        'quality': prediction['quality'], 'hand_assignment_version': models.version,
        'base_preprocessing_version': models.base_version, 'interval_seconds': prediction['interval_seconds'],
        'selected_source_frames_1based': frames,
        'requested_frame_interval_1based': [interval.first, interval.last] if interval.given else None,
        'selection_record': str(interval.path) if interval.path else None,
        'selection_sha256': sha256_file(interval.path) if interval.path else None,
        'limitations': LIMITATIONS, 'training': False, 'existing_models_changed': False}
    folder = output_dir or report_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f'feature_comparison_{stamp()}.json'
    write_json(output, record)
    return record, output
