"""KSL 영상에서 MediaPipe가 분류한 좌우 그대로 손과 상체 좌표를 뽑아 저장합니다."""
from collections import Counter
import hashlib

from ..common.arrays import load_arrays
from ..common.files import read_json, write_json
from ..common.folders import KSL_DATA, resolve_saved_path
from ..landmarks import (HAND_JOINTS, HAND_SLICES, JOINTS, POSE, POSE_JOINTS, SIDES, finite_joints, hand_counts,
                         present_hands, visible_shoulders)
from ..vision.detectors import hand_detector, library_versions, pose_detector, to_mediapipe
from ..vision.video import frame_time_ms, opened, read_frames, usable_fps, video_info
from .ksl_videos import VIDEO_NAME

SCHEMA = 'ksl-raw-hands-pose17-v1'
RAW_FOLDER = KSL_DATA / 'raw_coordinates'
PROGRESS_FRAMES = 30


def raw_paths(video, class_id):
    """영상의 좌표 파일(NPZ)과 설명 파일(JSON) 위치입니다."""
    target = RAW_FOLDER / f'{int(class_id):02d}' / f'{video.stem}.npz'
    return target, target.with_suffix('.json')


class RawExtractor:
    """손·상체 검출기의 모델을 받아 한 영상의 원시 좌표를 만듭니다."""

    def __init__(self, hand_model, pose_model):
        self.models = (hand_model, pose_model)
        self.hand_bytes, self.pose_bytes = [path.read_bytes() for path in self.models]

    def read(self, capture, fps):
        """프레임마다 좌표, 마스크, visibility를 모읍니다. 같은 이름의 손이 둘이면 비워 두고 셉니다."""
        import numpy as np
        frames, visibilities, issues = [], [], Counter()
        with hand_detector(self.hand_bytes) as hand_model, pose_detector(self.pose_bytes) as pose_model:
            for index, frame in enumerate(read_frames(capture)):
                image, timestamp = to_mediapipe(frame), frame_time_ms(index, fps)
                coordinates = np.full((JOINTS, 3), np.nan, dtype=np.float32)
                visibility = np.full(POSE_JOINTS, np.nan, dtype=np.float32)
                _store_hands(coordinates, hand_model.detect_for_video(image, timestamp), issues)
                _store_pose(coordinates, visibility, pose_model.detect_for_video(image, timestamp))
                # 없는 값은 NaN으로 남깁니다. visibility가 낮은 상체도 0으로 바꾸지 않습니다.
                coordinates[~finite_joints(coordinates)] = np.nan
                frames.append(coordinates)
                visibilities.append(visibility)
                if len(frames) % PROGRESS_FRAMES == 0:
                    print(f'처리: {len(frames)} 프레임', flush=True)
        return frames, visibilities, issues

    def model_hashes(self):
        return {path.name: hashlib.sha256(data).hexdigest()
                for path, data in zip(self.models, (self.hand_bytes, self.pose_bytes))}


def _store_hands(coordinates, result, issues):
    candidates = {side: [] for side in SIDES}
    for points, categories in zip(result.hand_landmarks, result.handedness):
        if categories and categories[0].category_name in candidates:
            candidates[categories[0].category_name].append(points)
    for side in SIDES:
        if len(candidates[side]) > 1:
            issues[f'ambiguous_{side}_frames'] += 1
        elif candidates[side] and len(candidates[side][0]) == HAND_JOINTS:
            coordinates[HAND_SLICES[side]] = [[p.x, p.y, p.z] for p in candidates[side][0]]


def _store_pose(coordinates, visibility, result):
    if result.pose_landmarks and len(result.pose_landmarks[0]) >= POSE_JOINTS:
        points = result.pose_landmarks[0][:POSE_JOINTS]
        coordinates[POSE] = [[p.x, p.y, p.z] for p in points]
        visibility[:] = [p.visibility for p in points]


def _check_frames(frames, expected):
    if not frames:
        raise RuntimeError('읽은 프레임이 없습니다. 동영상 재생 여부를 확인하세요.')
    if expected > 0 and len(frames) != expected:
        raise RuntimeError(f'읽은 프레임 {len(frames)} != 메타데이터 {expected}. 저장하지 않습니다. '
                           '영상 디코딩을 확인하세요.')


def _summary(present, visibility, issues):
    counts = hand_counts(present)
    return {
        'frame_count': len(present), 'features_per_frame': JOINTS * 3,
        'left_hand_present_frames': counts['left_present_frames'],
        'right_hand_present_frames': counts['right_present_frames'],
        'both_hands_missing_frames': counts['both_missing_frames'],
        'pose_present_frames': int(present[:, POSE].all(axis=1).sum()),
        'both_shoulders_visibility_ge_0_5_frames': int(visible_shoulders(visibility).sum()),
        'issues': dict(issues),
    }


def _metadata(video, signer, class_id, fps, extractor, summary):
    versions = library_versions()
    return {
        'schema_version': SCHEMA, 'source_video': str(video),
        'class_id': class_id, 'signer_id': signer,
        'signer_id_basis': 'filename prefix; same person across classes confirmed by user',
        'split': 'unassigned', 'mirrored_by_script': False,
        'fps_from_metadata': fps, 'timestamp_basis': 'frame_index / metadata_fps; assumes constant frame rate',
        'landmark_order': 'Left hand 0..20, Right hand 0..20, Pose 0..16; xyz',
        'coordinate_space': 'raw MediaPipe image landmarks; hand z and pose z have different origins',
        'missing_value': 'NaN in NPZ; landmark validity stored separately',
        'normalization': 'none', 'resampling': 'none',
        'versions': {name: versions[name] for name in ('mediapipe', 'opencv', 'numpy')},
        'model_sha256': extractor.model_hashes(), 'summary': summary,
    }


def extract_video(video, hand_model, pose_model):
    """영상 하나의 원시 좌표를 저장합니다. 이미 결과가 있으면 덮어쓰지 않고 멈춥니다."""
    import numpy as np
    match = VIDEO_NAME.fullmatch(video.name)
    if not video.is_file() or not match:
        raise ValueError('영상 경로와 파일명(예: 00_01.MP4)을 확인하세요.')
    signer, class_id = match.group(1), int(match.group(2))
    for path in (hand_model, pose_model):
        if not path.is_file():
            raise FileNotFoundError(f'모델 파일이 없습니다: {path}')
    paths = raw_paths(video, class_id)
    if any(path.exists() for path in paths):
        raise FileExistsError('동일한 결과가 이미 있습니다. 기존 결과를 먼저 확인하세요.')
    with opened(video, f'영상을 열 수 없습니다: {video}') as capture:
        info = video_info(capture)
        if not usable_fps(info.fps):
            raise ValueError(f'FPS 메타데이터를 확인할 수 없습니다: {info.fps}')
        extractor = RawExtractor(hand_model, pose_model)
        frames, visibilities, issues = extractor.read(capture, info.fps)
    _check_frames(frames, info.frames)
    points, visibility = np.stack(frames), np.stack(visibilities)
    present = finite_joints(points)
    summary = _summary(present, visibility, issues)
    values = points.reshape(len(frames), JOINTS * 3)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths[0], coordinates=values, landmark_valid=present,
                        timestamps_seconds=np.arange(len(frames)) / info.fps, pose_visibility=visibility)
    write_json(paths[1], _metadata(video, signer, class_id, info.fps, extractor, summary))
    if load_arrays(paths[0])['coordinates'].shape != values.shape:
        raise ValueError('저장 후 배열 크기 검증 실패')
    return summary, values.shape, paths


def _check_metadata(meta, video, model_hashes):
    if meta.get('schema_version') != SCHEMA:
        raise ValueError('기존 결과 스키마가 다릅니다.')
    if resolve_saved_path(meta['source_video']).resolve() != video.resolve():
        raise ValueError('기존 결과의 원본 영상 경로가 다릅니다.')
    signer, class_id = video.stem.split('_')
    if meta['signer_id'] != signer or int(meta['class_id']) != int(class_id):
        raise ValueError('기존 결과의 촬영자 또는 클래스가 다릅니다.')
    if meta.get('model_sha256') != model_hashes:
        raise ValueError('기존 결과와 현재 모델 파일이 다릅니다. 덮어쓰지 않습니다.')


def _check_arrays(data):
    import numpy as np
    values, mask, times = data['coordinates'], data['landmark_valid'], data['timestamps_seconds']
    count = len(values)
    if not count or values.shape != (count, JOINTS * 3) or mask.shape != (count, JOINTS) \
            or data['pose_visibility'].shape != (count, POSE_JOINTS) or times.shape != (count,):
        raise ValueError('저장된 배열 크기가 올바르지 않습니다.')
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('저장된 프레임 시각이 올바르지 않습니다.')
    if not np.array_equal(mask, finite_joints(values.reshape(count, JOINTS, 3))):
        raise ValueError('좌표와 검출 마스크가 일치하지 않습니다.')


def longest_run(flags):
    """참이 가장 길게 이어진 개수입니다."""
    longest = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return longest


def percent(flags):
    return round(float(flags.mean()) * 100, 2)


def inspect_result(video, coordinates, metadata, model_hashes):
    """저장된 좌표를 다시 읽어 검사하고, 검출 상태를 표에 적을 비율로 바꿉니다."""
    meta = read_json(metadata)
    _check_metadata(meta, video, model_hashes)
    data = load_arrays(coordinates)
    _check_arrays(data)
    mask = data['landmark_valid']
    left, right = present_hands(mask)
    missing = ~left & ~right
    summary = meta['summary']
    if summary['frame_count'] != len(mask) or summary['both_hands_missing_frames'] != int(missing.sum()):
        raise ValueError('저장된 요약과 실제 배열이 다릅니다.')
    return {
        'frame_count': len(mask), 'left_present_pct': percent(left), 'right_present_pct': percent(right),
        'both_missing_frames': int(missing.sum()), 'both_missing_pct': percent(missing),
        'longest_both_missing_run': longest_run(missing),
        'pose_present_pct': percent(mask[:, POSE].all(axis=1)),
        'shoulders_visible_pct': percent(visible_shoulders(data['pose_visibility'])),
        'ambiguous_left_frames': summary['issues'].get('ambiguous_Left_frames', 0),
        'ambiguous_right_frames': summary['issues'].get('ambiguous_Right_frames', 0),
    }
