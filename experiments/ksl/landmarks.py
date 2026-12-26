"""손과 상체 관절의 번호와 배열 안 위치입니다.

한 프레임은 관절 59개로 저장합니다. 왼손 0~20, 오른손 21~41, 상체(Pose 0~16) 42~58 순서입니다.
"""

HAND_JOINTS = 21
POSE_JOINTS = 17
JOINTS = 2 * HAND_JOINTS + POSE_JOINTS
SIDES = ('Left', 'Right')

LEFT_HAND = slice(0, HAND_JOINTS)
RIGHT_HAND = slice(HAND_JOINTS, 2 * HAND_JOINTS)
BOTH_HANDS = slice(0, 2 * HAND_JOINTS)
POSE = slice(2 * HAND_JOINTS, JOINTS)
HAND_SLICES = {'Left': LEFT_HAND, 'Right': RIGHT_HAND}

# 상체 배열 안에서의 번호와, 59개 배열 안에서의 번호입니다.
POSE_SHOULDERS = [11, 12]
POSE_WRISTS = [15, 16]
SHOULDERS = [POSE.start + joint for joint in POSE_SHOULDERS]
MIN_VISIBILITY = 0.5

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def finite_joints(points):
    """x, y(, z)가 모두 유한한 관절만 참인 마스크입니다."""
    import numpy as np
    return np.isfinite(points).all(axis=-1)


def present_hands(mask):
    """프레임마다 왼손과 오른손의 21개 관절이 모두 있는지 돌려줍니다."""
    return mask[:, LEFT_HAND].all(axis=1), mask[:, RIGHT_HAND].all(axis=1)


def no_hand_joint(mask):
    """양손 관절이 하나도 없는 프레임입니다."""
    return ~mask[:, BOTH_HANDS].any(axis=1)


def hand_counts(mask):
    """손 좌표가 있는 프레임과 양손이 모두 없는 프레임을 셉니다."""
    left, right = present_hands(mask)
    return {'left_present_frames': int(left.sum()), 'right_present_frames': int(right.sum()),
            'both_missing_frames': int(no_hand_joint(mask).sum())}


def visible_shoulders(visibility):
    """양쪽 어깨의 visibility가 모두 기준 이상인 프레임입니다."""
    import numpy as np
    shoulders = visibility[:, POSE_SHOULDERS]
    return np.isfinite(shoulders).all(axis=1) & (shoulders >= MIN_VISIBILITY).all(axis=1)
