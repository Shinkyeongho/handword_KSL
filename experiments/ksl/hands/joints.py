"""손 배정과 원시 좌표를 59개 관절 배열로 합치고 검사합니다."""
from ..landmarks import BOTH_HANDS, HAND_JOINTS, HAND_SLICES, JOINTS, POSE_JOINTS, SIDES, finite_joints


def _frame_hands(number, frame, row):
    """한 프레임의 배정을 (자리, 검출 번호, 좌표)로 차례로 돌려줍니다."""
    import numpy as np
    detections = {d['detection_index']: d for d in frame['detections']}
    if len(detections) != len(frame['detections']):
        raise ValueError('중복 검출 번호입니다.')
    used_sides, used_ids = set(), set()
    for assignment in row['assignments']:
        side, detection_id = assignment['side'], assignment['detection_index']
        if side not in SIDES or side in used_sides or detection_id in used_ids or detection_id not in detections:
            raise ValueError(f'{number}번의 손 배정이 올바르지 않습니다.')
        points = np.asarray(detections[detection_id]['landmarks'], dtype=np.float32)
        if points.shape != (HAND_JOINTS, 3) or not np.isfinite(points).all():
            raise ValueError('배정된 손 좌표 형식이 올바르지 않습니다.')
        yield side, detection_id, points
        used_sides.add(side)
        used_ids.add(detection_id)


def assemble_hands(raw_frames, rows):
    """배정된 손 좌표(프레임, 42, 3)와 검출 번호(프레임, 2)를 만듭니다. 없는 손은 NaN과 -1입니다."""
    import numpy as np
    if len(raw_frames) != len(rows):
        raise ValueError('원시 검출과 손 배정의 프레임 수가 다릅니다.')
    count = len(raw_frames)
    hands = np.full((count, 2 * HAND_JOINTS, 3), np.nan, dtype=np.float32)
    detection_ids = np.full((count, len(SIDES)), -1, dtype=np.int16)
    for index, (frame, row) in enumerate(zip(raw_frames, rows)):
        if frame['frame_number'] != index + 1 or row['frame_number'] != index + 1:
            raise ValueError('프레임 번호가 순서대로 연결되지 않습니다.')
        for side, detection_id, points in _frame_hands(index + 1, frame, row):
            hands[index, HAND_SLICES[side]] = points
            detection_ids[index, SIDES.index(side)] = detection_id
    return hands, detection_ids


def validate_arrays(arrays, hands):
    """저장할 177개 좌표가 원시 손 좌표·마스크와 맞는지 확인합니다."""
    import numpy as np
    count = len(hands)
    coordinates, valid = arrays['coordinates'], arrays['landmark_valid']
    if coordinates.shape != (count, JOINTS * 3) or valid.shape != (count, JOINTS):
        raise ValueError('177개 좌표 또는 59개 마스크 크기가 다릅니다.')
    points = coordinates.reshape(count, JOINTS, 3)
    if not np.array_equal(points[:, BOTH_HANDS], hands, equal_nan=True):
        raise ValueError('원시 손 좌표와 저장할 손 좌표가 다릅니다.')
    if not np.array_equal(valid, finite_joints(points)):
        raise ValueError('좌표와 검출 마스크가 일치하지 않습니다.')
    if not np.isnan(points[~valid]).all():
        raise ValueError('미검출은 세 좌표 모두 NaN이어야 합니다.')
    if any(arrays[name].shape != (count, POSE_JOINTS) for name in ('pose_visibility', 'pose_presence')):
        raise ValueError('상체 보조 정보 크기가 다릅니다.')
