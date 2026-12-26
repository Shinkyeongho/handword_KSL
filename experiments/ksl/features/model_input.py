"""관절 좌표에서 모델 입력 (30프레임, 177개 값)을 만드는 전체 순서입니다.

177 = 정규화한 관절 59개의 x, y(118개)와 관절이 있는지 나타내는 마스크(59개)입니다.
"""
from ..landmarks import JOINTS, finite_joints, no_hand_joint, present_hands
from .normalize import normalize
from .resample import MODEL_FRAMES, select_frames

XY_VALUES = 2 * JOINTS
BASE_VALUES = XY_VALUES + JOINTS
BASE_SHAPE = (MODEL_FRAMES, BASE_VALUES)


def join_features(xy_zero_filled, joint_mask):
    """0으로 채운 좌표 뒤에 마스크를 붙입니다."""
    import numpy as np
    return np.concatenate([xy_zero_filled.reshape(len(joint_mask), XY_VALUES), joint_mask.astype(np.float32)], axis=1)


def missing_hands(mask):
    """왼손과 오른손에서 관절이 하나라도 빠진 프레임을 셉니다."""
    left, right = present_hands(mask)
    return int((~left).sum()), int((~right).sum())


def unavailable_counts(mask):
    left, right = missing_hands(mask)
    return {'left_hand_unavailable': left, 'right_hand_unavailable': right,
            'both_hands_unavailable': int(no_hand_joint(mask).sum())}


def make_features(points, visibility, info, start, end):
    """영상 전체의 좌표에서 start 이상 end 미만(초) 구간의 모델 입력을 만듭니다."""
    import numpy as np
    count = len(points)
    times = np.arange(count, dtype=np.float64) / info.fps
    data, error = normalize(points, finite_joints(points), visibility, info.width, info.height)
    data.update(source_frame_indices=np.arange(count, dtype=np.int64), timestamps_seconds=times,
                word_interval_mask=(times >= start) & (times < end))
    selected, word = select_frames(data)
    left, right = missing_hands(selected['joint_mask'])
    quality = {'interval_frames': len(word), 'normalizable_selected_frames': int(selected['normalizable_frame'].sum()),
               'left_hand_unavailable': left, 'right_hand_unavailable': right, 'inverse_error_pixels': error}
    return join_features(selected['xy_zero_filled'], selected['joint_mask']), selected, quality
