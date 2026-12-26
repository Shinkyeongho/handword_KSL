"""좌우를 배정한 손과 새로 읽은 상체를 합쳐, 영상 전체의 177개 원시 좌표를 만듭니다."""
from ..common.arrays import save_arrays
from ..common.files import read_json, sha256_file, write_json
from ..common.folders import KSL_DATA, POSE_MODEL, latest, new_run_folder, resolve_saved_path
from ..features.model_input import missing_hands
from ..hands.joints import assemble_hands, validate_arrays
from ..landmarks import JOINTS, POSE, finite_joints, no_hand_joint, visible_shoulders
from ..review.coordinates import ASSIGNED_SCHEMA
from ..vision.detectors import library_versions
from ..vision.pose import PoseMessages, PoseReader, drop_partial_joints
from ..vision.raw_hands import SCHEMA as RAW_HANDS_SCHEMA
from ..vision.video import opened, usable_fps, video_info

TRACKING_FOLDER = KSL_DATA / 'hand_tracking_pilot'
RESULT_FOLDER = KSL_DATA / 'mediapipe177_pilot'
SEGMENT_FOLDER = KSL_DATA / 'aihub_word_segments'
MESSAGES = PoseMessages(
    too_many='손 결과보다 영상 프레임이 많습니다.', time_differs='손과 상체 추출의 프레임 시각이 다릅니다.',
    too_few_joints='상체 관절 수가 부족합니다.', progress='상체 추출: {count}/{total}프레임',
    count_differs='영상 {count}프레임, 손 결과 {total}프레임: 저장하지 않습니다.')


class Sources:
    """원시 손 검출, 손 배정, 단어 구간이 모두 같은 영상의 것인지 확인하고 들고 있습니다."""

    def __init__(self, raw_path, pilot_path=None, segment_path=None, model_path=POSE_MODEL):
        self.raw_path = raw_path.resolve()
        self.sequence = self.raw_path.stem
        self.raw = read_json(self.raw_path)
        if self.raw.get('schema_version') != RAW_HANDS_SCHEMA:
            raise ValueError('지원하지 않는 원시 진단 형식입니다.')
        self.pilot_path = (pilot_path or self._latest_pilot()).resolve()
        self.pilot = read_json(self.pilot_path)
        if resolve_saved_path(self.pilot['source_raw']).resolve() != self.raw_path:
            raise ValueError('손 배정 결과가 참조하는 원시 파일이 다릅니다.')
        self.segment_path = (segment_path or self._only_segment()).resolve()
        self.segment = read_json(self.segment_path)
        self.video = resolve_saved_path(self.raw['source_video']).resolve()
        self.model_path = model_path
        self._check_video()
        self.hashes = {str(path): sha256_file(path)
                       for path in (self.raw_path, self.pilot_path, self.segment_path, self.model_path)}

    def _latest_pilot(self):
        return latest(TRACKING_FOLDER.glob(f'{self.sequence}_*.json'), '먼저 손 배정 실험을 실행하세요.')

    def _only_segment(self):
        candidates = list(SEGMENT_FOLDER.rglob(f'{self.sequence}.json'))
        if len(candidates) != 1:
            raise ValueError('라벨 구간 메타데이터를 하나로 특정할 수 없습니다.')
        return candidates[0]

    def _check_video(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        if resolve_saved_path(self.segment['source_video']).resolve() != self.video \
                or self.segment['sequence_id'] != self.sequence:
            raise ValueError('라벨 구간의 영상이 다릅니다.')
        if sha256_file(self.video) != self.raw['video_sha256']:
            raise ValueError('손 추출 이후 원본 영상 내용이 변경됐습니다.')

    def check_unchanged(self):
        """좌표를 읽는 동안 입력 파일이 바뀌지 않았는지 다시 확인합니다."""
        for path, expected in self.hashes.items():
            if sha256_file(resolve_saved_path(path)) != expected:
                raise ValueError('추출 중 입력 파일이 변경됐습니다.')
        if sha256_file(self.video) != self.raw['video_sha256']:
            raise ValueError('추출 중 영상이 변경됐습니다.')


def _read_pose(sources):
    """상체 좌표와 영상의 프레임 속도를 읽습니다."""
    reader = PoseReader(sources.model_path.read_bytes(), MESSAGES)
    raw, segment = sources.raw, sources.segment
    with opened(sources.video, '영상 열기 실패') as capture:
        fps = video_info(capture).fps
        if not usable_fps(fps, 240) or abs(fps - raw['fps']) > 1e-5 or abs(fps - segment['fps_from_preflight']) > 1e-5:
            raise ValueError('영상 FPS와 기존 결과가 다릅니다.')
        return reader.read(capture, raw['frames'], fps), fps


def _arrays(sources, hands, detection_ids, pose, fps):
    import numpy as np
    count = len(hands)
    points = np.concatenate((hands, drop_partial_joints(pose['points'])), axis=1)
    times = np.arange(count, dtype=np.float64) / fps
    segment = sources.segment
    in_word = (times >= segment['label_start_seconds']) & (times < segment['label_end_seconds'])
    return {'coordinates': points.reshape(count, JOINTS * 3), 'landmark_valid': finite_joints(points),
            'pose_visibility': pose['visibility'], 'pose_presence': pose['presence'],
            'source_frame_indices': np.arange(count, dtype=np.int64), 'timestamps_seconds': times,
            'word_interval_mask': in_word, 'hand_detection_indices': detection_ids}


def _summary(arrays):
    word = arrays['word_interval_mask']
    valid = arrays['landmark_valid'][word]
    left, right = missing_hands(valid)
    return {'frames_total': len(word), 'features_per_frame': JOINTS * 3, 'word_frames': int(word.sum()),
            'word_left_hand_missing_frames': left, 'word_right_hand_missing_frames': right,
            'word_both_hands_missing_frames': int(no_hand_joint(valid).sum()),
            'word_pose17_finite_frames': int(valid[:, POSE].all(axis=1).sum()),
            'word_shoulders_visibility_ge_0_5_frames':
                int(visible_shoulders(arrays['pose_visibility'][word]).sum())}


def _metadata(sources, fps, summary):
    raw, segment, versions = sources.raw, sources.segment, library_versions()
    return {
        'schema_version': ASSIGNED_SCHEMA, 'source_video': str(sources.video), 'video_sha256': raw['video_sha256'],
        'sequence_id': sources.sequence, 'class_id': segment['class_id'], 'signer_group': segment['signer_group'],
        'signer_identity_verified': False, 'split': 'unassigned', 'fps': fps,
        'timestamp_basis': 'frame_index / metadata FPS; assumes constant frame rate',
        'landmark_order': 'Left hand 0..20, Right hand 0..20, MediaPipe Pose 0..16; each xyz',
        'coordinate_space': 'MediaPipe image landmarks, no mirroring; raw hand and pose z have different origins; '
                            'not a common metric 3D skeleton',
        'missing_value': 'NaN; landmark_valid is finite-coordinate availability, NOT geometric accuracy',
        'pose_policy': 'finite coordinates retained; visibility and presence saved separately; '
                       'no visibility filtering',
        'hand_assignment_settings': sources.pilot['settings'],
        'hand_assignment_limitation': 'Model-seeded anatomical labels and heuristic temporal matching; '
                                      'not fully validated. Pilot lacked extraction-time source hash.',
        'inputs_sha256': sources.hashes, 'hand_model_sha256_from_raw': raw['hand_model_sha256'],
        'versions': {name: versions[name] for name in ('numpy', 'opencv', 'mediapipe')},
        'label_start_seconds': segment['label_start_seconds'], 'label_end_seconds': segment['label_end_seconds'],
        'normalization': 'none', 'resampling': 'none', 'interpolation': 'none', 'training': False,
        'summary': summary}


def build_coordinates(sources):
    """좌표와 설명 파일을 새 폴더에 저장하고 (요약, 배열 크기, NPZ, JSON 경로)를 돌려줍니다."""
    hands, detection_ids = assemble_hands(sources.raw['frames'], sources.pilot['frames'])
    if not len(hands):
        raise ValueError('빈 영상입니다.')
    pose, fps = _read_pose(sources)
    arrays = _arrays(sources, hands, detection_ids, pose, fps)
    validate_arrays(arrays, hands)
    if not arrays['word_interval_mask'].any():
        raise ValueError('단어 구간이 비어 있습니다.')
    sources.check_unchanged()
    summary = _summary(arrays)
    metadata = _metadata(sources, fps, summary)
    npz_path = new_run_folder(RESULT_FOLDER) / f'{sources.sequence}.npz'
    save_arrays(npz_path, arrays, '저장 후 재읽기 불일치: {name}')
    metadata.update(array_sha256=sha256_file(npz_path), save_reload_verified=True)
    json_path = npz_path.with_suffix('.json')
    write_json(json_path, metadata)
    return summary, arrays['coordinates'].shape, npz_path, json_path
