"""영상 하나로 학습해 둔 kNN 모델의 단어 후보를 확인합니다."""
from ..common.files import sha256_file, read_json, write_json
from ..common.folders import HAND_MODEL, KSL_DATA, POSE_MODEL, new_run_folder
from ..features.model_input import BASE_SHAPE, make_features
from ..hands.assignment import assign
from ..hands.joints import assemble_hands
from ..hands.tracking import assignment_settings
from ..models.code_identity import matches_assignment
from ..models.knn import MODEL_FILE, KnnModel
from ..models.versions import BASE_V1, BASE_V2, BASE_VERSIONS, experiment_version
from ..vision.detectors import library_versions
from ..vision.pose import PoseReader, drop_partial_joints
from ..vision.raw_hands import extract
from ..vision.video import opened, usable_fps, video_info
from ..vocabulary import display_name

RESULT_FOLDER = KSL_DATA / 'new_video_predictions'
MAX_FPS = 240
LIMITATIONS = ['8개 중 한 후보를 고르는 실험이며 기타·모르는 동작을 거부하는 기능 없음.',
               '이웃 투표 비율은 정답 확률이 아님. k=1이면 오답도 1.0.',
               '한 번의 수어 동작 구간 입력이 필요함. 문장·연속 수어 번역 아님.',
               '실제 정답과의 비교는 사용자 확인이 필요함.']


def assignment_for_model(spec):
    """모델이 학습할 때 쓴 손 배정 버전입니다. 기본 XY 특징(177개)을 쓰는 모델만 받습니다."""
    version = spec.get('preprocessing_version')
    if version == BASE_V1:
        return 'v1'
    if version == experiment_version('original') and spec.get('feature_variant') == 'original' \
            and spec.get('base_preprocessing_version') == BASE_V2:
        return 'v2'
    raise ValueError('단계별 좌표 추출에는 기본 XY 특징 모델이 필요합니다. 모델과 손 배정 버전을 확인하세요.')


class VideoWordPredictor:
    """모델과 손 배정 버전을 정해 두고, 영상과 구간을 받아 예측합니다."""

    def __init__(self, model_dir):
        import numpy as np
        self.model_dir = model_dir
        self.spec = read_json(model_dir / 'preprocessing.json')
        self.assignment = assignment_for_model(self.spec)
        if self.assignment == 'v2' and not matches_assignment(self.spec['assignment_script_sha256']):
            raise ValueError('학습 당시와 새 손 배정 코드가 다릅니다.')
        self.model = KnnModel.load(model_dir)
        x = self.model.train_x
        if self.model.classes != self.spec['class_names'] or x.ndim != 2 \
                or x.shape[1] != BASE_SHAPE[0] * BASE_SHAPE[1] or not np.isfinite(x).all():
            raise ValueError('모델 배열·클래스 구성이 다릅니다.')

    def _read_points(self, video, raw, start, end):
        """영상의 관절 좌표를 읽습니다. (좌표, visibility, 영상 정보, 구간 끝)을 돌려줍니다."""
        import numpy as np
        with opened(video, '영상 열기 실패') as capture:
            info = video_info(capture)
            if not usable_fps(info.fps, MAX_FPS) or min(info.width, info.height) <= 0 \
                    or abs(info.fps - raw['fps']) > 1e-5:
                raise ValueError('영상 크기·FPS를 확인하세요.')
            frames = raw['frames']
            duration = len(frames) / info.fps
            end = duration if end is None else end
            if not np.isfinite([start, end]).all() or not 0 <= start < end <= duration + 1e-6:
                raise ValueError('선택 구간은 영상 안에서 시작 < 끝이어야 합니다.')
            hands, _ = assemble_hands(frames, assign(frames, info.height / info.width, self.assignment))
            pose = PoseReader(POSE_MODEL.read_bytes()).read(capture, frames, info.fps)
        return np.concatenate([hands, drop_partial_joints(pose['points'])], axis=1), pose['visibility'], info, end

    def predict(self, video, start=0.0, end=None):
        """원시 검출, 모델 입력, 예측 기록을 새 폴더에 저장하고 (기록, 기록 경로)를 돌려줍니다."""
        import numpy as np
        video_hash = sha256_file(video)
        folder = new_run_folder(RESULT_FOLDER)
        raw = extract(video, HAND_MODEL, folder / 'raw_hands.json')
        points, visibility, info, end = self._read_points(video, raw, start, end)
        features, selected, quality = make_features(points, visibility, info, start, end)
        candidate, votes = self.model.predict_one(features)
        if sha256_file(video) != video_hash:
            raise ValueError('처리 중 영상이 변경됐습니다.')
        report = {
            'video': str(video), 'video_sha256': video_hash,
            'model_sha256': sha256_file(self.model_dir / MODEL_FILE),
            'preprocessing_version': BASE_VERSIONS[self.assignment],
            'model_preprocessing_version': self.spec['preprocessing_version'],
            'hand_assignment_version': self.assignment, 'candidate': candidate,
            'candidate_display': display_name(candidate), 'k': self.model.k, 'neighbor_vote_fraction': votes,
            'interval_seconds': [start, end], 'quality': quality,
            'hand_assignment_settings': assignment_settings(),
            'model_sha256_assets': {path.name: sha256_file(path) for path in (POSE_MODEL, HAND_MODEL)},
            'versions': library_versions(), 'limitations': LIMITATIONS, 'training': False}
        np.savez_compressed(folder / 'input_features.npz', X=features, **selected)
        write_json(folder / 'prediction.json', report)
        return report, folder / 'prediction.json'
