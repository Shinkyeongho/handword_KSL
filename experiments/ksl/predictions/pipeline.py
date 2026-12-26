"""영상 파일 하나를 끝까지 처리해 단어 후보를 만드는 서버용 처리기입니다.

손 검출 → 좌우 배정 → 상체 검출 → 특징 → 예측 순서이며, 단계마다 걸린 시간과 결과 파일을 남깁니다.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import time
import uuid

from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file, write_json
from ..features.hand_local import transform
from ..features.model_input import make_features
from ..hands.assignment import assign
from ..hands.joints import assemble_hands
from ..models.code_identity import matches_assignment
from ..models.predictor import SignFeaturePredictor, feature_request
from ..models.versions import BASE_V2, LOCAL_VARIANT
from ..vision.detectors import library_versions
from ..vision.pose import PoseMessages, PoseReader, drop_partial_joints
from ..vision.raw_hands import extract
from ..vision.video import codec_name, opened, usable_fps, video_info

MAX_BYTES = 50 * 1024 * 1024
MAX_FRAMES = 1000
MAX_SECONDS = 10
MAX_SIDE = 1920
MAX_FPS = 240
MESSAGES = PoseMessages(
    too_many='손·Pose 프레임 수 불일치', time_differs='손·Pose 시각 불일치', too_few_joints='Pose 관절 수 부족',
    progress='Pose 처리: {count}/{total}프레임', count_differs='손·Pose 프레임 수 불일치')
LIMITS = ['로컬 파일 처리 재현 검사. 업로드 API·Kafka 워커 연결 전.',
          '영상 디코딩은 손·Pose 추출 때 각각 수행. 대규모 최적화 전.',
          '원본 영상·수어 구간을 재사용한 검사이며 새로운 정확도 평가가 아님.',
          '일정 FPS인 기존 촬영 영상 기준. VFR·모바일 회전·코덱 호환성은 별도 검증 필요.']


class StageTimer:
    """단계마다 걸린 시간을 밀리초로 모읍니다."""

    def __init__(self):
        self.started = time.perf_counter()
        self.stages = {}

    @contextmanager
    def stage(self, name):
        begin = time.perf_counter()
        yield
        self.stages[name] = (time.perf_counter() - begin) * 1000

    def total(self):
        return (time.perf_counter() - self.started) * 1000


def _check_info(info):
    if not usable_fps(info.fps, MAX_FPS) or not 0 < info.frames <= MAX_FRAMES or min(info.width, info.height) <= 0:
        raise ValueError('FPS·영상 크기·프레임 수를 확인하세요.')
    if info.frames / info.fps > MAX_SECONDS or max(info.width, info.height) > MAX_SIDE:
        raise ValueError('이번 로컬 실험은 10초 이하·긴 변 1920px 이하 영상만 처리합니다.')


def _checked_interval(first, last, total):
    last = total if last is None else last
    if not isinstance(first, int) or not isinstance(last, int) or not 1 <= first <= last <= total:
        raise ValueError('동작 구간은 1부터 시작하며 시작·끝 프레임을 모두 포함합니다.')
    return first, last


class VideoFeaturePipeline:
    """모델과 검출기 파일을 한 번 읽어 두고, 영상마다 process를 부릅니다."""

    def __init__(self, model_dir, assets_dir):
        begin = time.perf_counter()
        self.engine = SignFeaturePredictor(model_dir)
        self.spec = self.engine.spec
        if not matches_assignment(self.spec.get('assignment_script_sha256')):
            raise ValueError('모델 생성 당시와 v2 손 배정 코드가 다릅니다.')
        self.hand_model, self.pose_model = (
            Path(assets_dir) / name for name in ('hand_landmarker.task', 'pose_landmarker_lite.task'))
        self.asset_hashes = {path.name: sha256_file(path) for path in (self.hand_model, self.pose_model)}
        self.model_load_ms = (time.perf_counter() - begin) * 1000

    def process(self, video, output, first_frame=1, last_frame=None):
        """영상 하나의 산출물을 새 output 폴더에 저장하고 처리 기록을 돌려줍니다."""
        timer = StageTimer()
        video, output = Path(video).resolve(), Path(output)
        video_hash, info, codec = self._open(video, output)
        first, last = _checked_interval(first_frame, last_frame, info.frames)
        points, visibility, detection_ids = self._read_points(video, output, info, timer)
        with timer.stage('features'):
            base, selected, quality = self._features(points, visibility, info, first, last)
            transformed = transform(base, LOCAL_VARIANT)
        request = feature_request(str(uuid.uuid4()), base)
        response = self.engine.predict(request)
        if sha256_file(video) != video_hash:
            raise ValueError('처리 중 원본 영상이 변경됐습니다.')
        _save_outputs(output, {'coordinates': points, 'pose_visibility': visibility, 'detection_ids': detection_ids},
                      {'X': base, 'transformed': transformed, **selected},
                      {'request.json': request, 'response.json': response})
        report = {
            'schema_version': 'server-video-pipeline-experiment-v1',
            'created_at': datetime.now(timezone.utc).isoformat(),
            'video': str(video), 'video_sha256': video_hash, 'video_bytes': video.stat().st_size,
            'video_info': {'width': info.width, 'height': info.height, 'fps': info.fps, 'frames': info.frames,
                           'duration_seconds': info.frames / info.fps, 'codec_fourcc': codec},
            'frame_interval_1based_inclusive': [first, last],
            'timestamp_basis': '원본 프레임 번호 / 메타데이터 FPS. 일정 프레임레이트 영상 전제.',
            'selected_source_frames_1based': (selected['source_frame_indices'] + 1).tolist(),
            'base_shape': list(base.shape), 'model_shape': list(transformed.shape), 'quality': quality,
            'candidate': response['candidate'], 'model_sha256': self.engine.model_hash,
            'asset_sha256': self.asset_hashes, 'assignment_version': 'v2', 'preprocessing_version': BASE_V2,
            'versions': library_versions(),
            'timing_ms': {'model_load': self.model_load_ms, **timer.stages, 'knn': response['feature_inference_ms'],
                          'processing_with_output': timer.total()},
            'output_sha256': {path.name: sha256_file(path) for path in output.iterdir() if path.is_file()},
            'limits': LIMITS, 'training': False}
        write_json(output / 'report.json', report)
        return report

    def _open(self, video, output):
        _check_file(video)
        output.mkdir(parents=True, exist_ok=False)
        video_hash = sha256_file(video)
        with opened(video, '영상 열기 실패') as capture:
            info, codec = video_info(capture), codec_name(capture)
        _check_info(info)
        return video_hash, info, codec

    def _read_points(self, video, output, info, timer):
        """손과 상체를 읽어 (59개 관절 좌표, visibility, 검출 번호)를 만듭니다."""
        import numpy as np
        with timer.stage('hands'):
            raw = extract(video, self.hand_model, output / 'raw_hands.json')
            if len(raw['frames']) != info.frames or abs(raw['fps'] - info.fps) > 1e-5:
                raise ValueError('영상 메타데이터와 손 추출 프레임이 다릅니다.')
        with timer.stage('assignment'):
            rows = assign(raw['frames'], info.height / info.width, 'v2')
            hands, detection_ids = assemble_hands(raw['frames'], rows)
        with timer.stage('pose'), opened(video, '상체 추출용 영상 열기 실패') as capture:
            pose = PoseReader(self.pose_model.read_bytes(), MESSAGES).read(capture, raw['frames'], info.fps)
        return np.concatenate([hands, drop_partial_joints(pose['points'])], axis=1), pose['visibility'], detection_ids

    @staticmethod
    def _features(points, visibility, info, first, last):
        base, selected, quality = make_features(points, visibility, info, (first - 1) / info.fps, last / info.fps)
        frames = selected['source_frame_indices']
        if frames[0] != first - 1 or frames[-1] != last - 1:
            raise ValueError('선택 구간과 실제 선택 프레임의 경계가 다릅니다.')
        return base, selected, quality


def _check_file(video):
    if not video.is_file():
        raise FileNotFoundError(f'영상 파일을 찾을 수 없습니다: {video}')
    if video.stat().st_size > MAX_BYTES:
        raise ValueError('이번 로컬 실험은 50MiB 이하 파일만 처리합니다.')


def _save_outputs(output, coordinates, features, documents):
    """배열과 JSON을 저장하고 다시 읽어 같은지 확인합니다."""
    import numpy as np
    np.savez_compressed(output / 'raw_coordinates.npz', **coordinates)
    np.savez_compressed(output / 'input_features.npz', **features)
    for name, value in documents.items():
        write_json(output / name, value)
        if read_json(output / name) != value:
            raise ValueError('JSON 재읽기 불일치')
    saved = load_arrays(output / 'input_features.npz')
    if any(not np.array_equal(saved[name], features[name]) for name in ('X', 'joint_mask')):
        raise ValueError('특징 저장 후 재읽기 불일치')
