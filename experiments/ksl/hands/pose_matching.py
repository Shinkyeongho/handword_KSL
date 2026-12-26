"""상체의 손목 위치로 왼손·오른손을 정하는 실험입니다. 앞뒤 프레임은 보지 않습니다."""
from collections import Counter
import itertools

from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file, write_json, write_rows
from ..common.folders import KSL_DATA, resolve_saved_path
from ..datasets.ksl_raw import SCHEMA as KSL_RAW_SCHEMA
from ..landmarks import (BOTH_HANDS, HAND_JOINTS, HAND_SLICES, JOINTS, MIN_VISIBILITY, POSE, POSE_JOINTS,
                         POSE_SHOULDERS, POSE_WRISTS, SIDES, finite_joints, hand_counts)
from ..vision.raw_hands import SCHEMA as RAW_HANDS_SCHEMA
from ..vision.video import opened

SCHEMA = 'ksl-pose-assignment-experiment-v1'
RESULT_FOLDER = KSL_DATA / 'assignment_experiment'
MAX_DISTANCE = 0.75
MIN_MARGIN = 0.25
SETTINGS = {'pose_visibility_min': MIN_VISIBILITY, 'max_wrist_distance_shoulder_units': MAX_DISTANCE,
            'min_cost_margin_shoulder_units': MIN_MARGIN, 'validated': False}


def choose_assignment(wrists, references, scale, max_distance=MAX_DISTANCE, min_margin=MIN_MARGIN):
    """검출한 손목과 상체 손목이 가장 가까운 조합을 고릅니다.

    위치는 픽셀, 거리 기준은 어깨너비 단위입니다. (검출 순서, 0=왼손·1=오른손) 목록과 상태를 돌려줍니다.
    """
    import numpy as np
    if len(wrists) not in (1, 2) or not np.isfinite(scale) or scale <= 1:
        return [], 'no_valid_detections_or_scale'
    costs = []
    for sides in itertools.permutations((0, 1), len(wrists)):
        distances = [float(np.linalg.norm(wrist - references[side]) / scale) for wrist, side in zip(wrists, sides)]
        costs.append((sum(distances), sides, distances))
    costs.sort(key=lambda item: item[0])
    best, second = costs
    if any(value > max_distance for value in best[2]):
        return [], 'too_far_from_pose_wrist'
    if second[0] - best[0] < min_margin:
        return [], 'ambiguous_pose_matching'
    return list(enumerate(best[1])), 'pose_matched'


def _checked_sources(raw_path, coordinates_path):
    """원시 손 검출과 원시 좌표가 같은 영상·모델에서 나왔는지 확인합니다."""
    raw = read_json(raw_path)
    meta = read_json(coordinates_path.with_suffix('.json'))
    video = resolve_saved_path(meta['source_video'])
    if raw.get('schema_version') != RAW_HANDS_SCHEMA or meta.get('schema_version') != KSL_RAW_SCHEMA:
        raise ValueError('입력 스키마가 올바르지 않습니다.')
    if raw['video_sha256'] != sha256_file(video) \
            or resolve_saved_path(raw['source_video']).resolve() != video.resolve():
        raise ValueError('원시 진단 결과와 원본 영상이 다릅니다.')
    if raw['hand_model_sha256'] != meta['model_sha256']['hand_landmarker.task']:
        raise ValueError('두 추출 결과의 손 모델이 다릅니다.')
    return raw, meta, video


def _check_same_frames(raw, data):
    import numpy as np
    coordinates, times = data['coordinates'], data['timestamps_seconds']
    count = len(coordinates)
    if coordinates.shape != (count, JOINTS * 3) or data['pose_visibility'].shape != (count, POSE_JOINTS) \
            or len(raw['frames']) != count or times.shape != (count,):
        raise ValueError('프레임 수 또는 배열 크기가 다릅니다.')
    if not np.allclose([f['timestamp_ms'] for f in raw['frames']], times * 1000, atol=0.51):
        raise ValueError('두 추출 결과의 시각이 일치하지 않습니다.')
    if [f['frame_number'] for f in raw['frames']] != list(range(1, count + 1)):
        raise ValueError('원시 검출 프레임 번호가 순서대로 있지 않습니다.')


def _pixel_scale(video):
    import numpy as np
    with opened(video, check=False) as capture:
        ok, image = capture.read()
    if not ok:
        raise RuntimeError('원본 영상 크기를 확인할 수 없습니다.')
    return np.array([image.shape[1], image.shape[0]], dtype=float)


def _match_frame(frame, pose, visibility, pixel_scale):
    """한 프레임의 (배정한 손 목록, 상태)를 만듭니다. 배정한 손 = (자리 이름, 검출 번호, 좌표)입니다."""
    import numpy as np
    used = POSE_SHOULDERS + POSE_WRISTS
    if not np.isfinite(pose[used, :2]).all() or not np.isfinite(visibility[used]).all() \
            or (visibility[used] < MIN_VISIBILITY).any():
        return [], 'pose_reference_unreliable'
    left, right = POSE_SHOULDERS
    shoulder_width = float(np.linalg.norm((pose[left, :2] - pose[right, :2]) * pixel_scale))
    hands = []
    for detection in frame['detections']:
        points = np.asarray(detection['landmarks'], dtype=float)
        if points.shape == (HAND_JOINTS, 3) and np.isfinite(points).all():
            hands.append((detection['detection_index'], points))
    assignment, status = choose_assignment([points[0, :2] * pixel_scale for _, points in hands],
                                           pose[POSE_WRISTS, :2] * pixel_scale, shoulder_width)
    return [(SIDES[side], *hands[position]) for position, side in assignment], status


def match_all(raw, data, pixel_scale):
    """상체 좌표는 그대로 두고 손 좌표만 다시 배정한 배열과, 프레임별 기록을 만듭니다."""
    import numpy as np
    points = data['coordinates'].reshape(-1, JOINTS, 3).copy()
    points[:, BOTH_HANDS] = np.nan
    rows = []
    for index, frame in enumerate(raw['frames']):
        chosen, status = _match_frame(frame, points[index, POSE], data['pose_visibility'][index], pixel_scale)
        row = {'frame': index + 1, 'raw_hands': len(frame['detections']),
               'duplicate_labels': '|'.join(frame['duplicate_labels']),
               'left_detection': '', 'right_detection': '', 'status': status}
        for side, detection_id, hand in chosen:
            points[index, HAND_SLICES[side]] = hand
            row[f'{side.lower()}_detection'] = detection_id
        rows.append(row)
    return points, rows


def result_paths(coordinates_path, class_id):
    output = RESULT_FOLDER / f'{int(class_id):02d}' / coordinates_path.name
    return [output, output.with_suffix('.json'), output.with_suffix('.csv')]


def run_experiment(raw_path, coordinates_path):
    """배정 결과를 새 파일로 저장하고, 배정 전후의 손 개수 비교와 저장 위치를 돌려줍니다."""
    import numpy as np
    raw, meta, video = _checked_sources(raw_path, coordinates_path)
    data = load_arrays(coordinates_path)
    _check_same_frames(raw, data)
    points, rows = match_all(raw, data, _pixel_scale(video))
    count, mask = len(points), finite_joints(points)
    before = finite_joints(data['coordinates'].reshape(count, JOINTS, 3))
    comparison = {'before': hand_counts(before), 'experiment': hand_counts(mask)}
    outputs = result_paths(coordinates_path, meta['class_id'])
    if any(path.exists() for path in outputs):
        raise FileExistsError('실험 결과가 이미 있습니다. 기존 결과를 먼저 확인하세요.')
    metadata = {
        **meta, 'schema_version': SCHEMA,
        'assignment_method': 'independent per-frame Pose wrist matching; no temporal tracking',
        'experimental_settings': SETTINGS,
        'input_raw_sha256': sha256_file(raw_path), 'input_coordinates_sha256': sha256_file(coordinates_path),
        'comparison': comparison,
        'summary': {'frame_count': count, 'assignment_status_counts': dict(Counter(row['status'] for row in rows))}}
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    values = points.reshape(count, JOINTS * 3)
    np.savez_compressed(outputs[0], coordinates=values, landmark_valid=mask,
                        timestamps_seconds=data['timestamps_seconds'], pose_visibility=data['pose_visibility'])
    write_json(outputs[1], metadata)
    write_rows(outputs[2], rows)
    if not np.array_equal(load_arrays(outputs[0])['coordinates'], values, equal_nan=True):
        raise ValueError('배열 저장 후 비교 실패')
    return comparison, outputs


def validate_existing(output, raw_path, source):
    """저장된 실험 결과가 지금의 입력과 맞는지 다시 확인하고 (프레임 수, 배정 전, 배정 후)를 돌려줍니다."""
    import numpy as np
    meta = read_json(output.with_suffix('.json'))
    if meta.get('schema_version') != SCHEMA:
        raise ValueError('실험 결과 스키마가 다릅니다.')
    if meta.get('input_raw_sha256') != sha256_file(raw_path) \
            or meta.get('input_coordinates_sha256') != sha256_file(source):
        raise ValueError('기존 실험의 입력이 변경됐습니다. 자동 덮어쓰기를 하지 않습니다.')
    if meta.get('experimental_settings') != SETTINGS:
        raise ValueError('기존 실험 설정이 다릅니다.')
    data, old = load_arrays(output), load_arrays(source)
    coordinates, mask, previous = data['coordinates'], data['landmark_valid'], old['coordinates']
    count = len(coordinates)
    if not count or coordinates.shape != (count, JOINTS * 3) or mask.shape != (count, JOINTS) \
            or previous.shape != coordinates.shape:
        raise ValueError('실험 배열 크기가 올바르지 않습니다.')
    valid = finite_joints(coordinates.reshape(count, JOINTS, 3))
    if not np.array_equal(mask, valid):
        raise ValueError('실험 좌표와 검출 마스크가 다릅니다.')
    if not np.array_equal(coordinates[:, POSE.start * 3:], previous[:, POSE.start * 3:], equal_nan=True):
        raise ValueError('보존해야 할 상체 좌표가 변경됐습니다.')
    if not np.array_equal(data['timestamps_seconds'], old['timestamps_seconds']):
        raise ValueError('실험 시각과 기존 시각이 다릅니다.')
    before, after = hand_counts(finite_joints(previous.reshape(count, JOINTS, 3))), hand_counts(valid)
    if meta['comparison'] != {'before': before, 'experiment': after}:
        raise ValueError('비교 요약과 좌표가 일치하지 않습니다.')
    return count, before, after
