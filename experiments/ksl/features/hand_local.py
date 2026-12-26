"""손 모양(손목 기준)과 손 위치(어깨 기준)를 나누어 표현하는 실험용 변환입니다.

학습한 모델은 이 파일의 해시를 함께 저장합니다. 내용을 바꾸면 이전 모델을 쓸 수 없으므로,
계산이 같다고 확인한 경우에만 models/code_identity.py의 표에 새 해시를 더합니다.
"""
VARIANTS = ('original', 'local_hands_keep_pose', 'local_hands_keep_pose_add_wrists')
FRAMES, VALUES, JOINTS = 30, 177, 59
XY_VALUES = 2 * JOINTS
HAND_JOINTS = 21
WRISTS = [0, HAND_JOINTS]


def _checked(features, variant):
    import numpy as np
    x = np.asarray(features, dtype=np.float32)
    if variant not in VARIANTS:
        raise ValueError('지원하지 않는 특징 구성입니다.')
    if x.ndim not in (2, 3) or x.shape[-2:] != (FRAMES, VALUES) or not np.isfinite(x).all():
        raise ValueError('입력은 유한한 값의 (30,177) 또는 (N,30,177)이어야 합니다.')
    if not np.isin(x[..., XY_VALUES:], [0, 1]).all():
        raise ValueError('검출 마스크는 0 또는 1이어야 합니다.')
    return x


def _hands_from_wrist(xy, mask):
    """손 관절을 각 손목에서의 거리로 바꿉니다. 손목이 없으면 그 손 전체를 없음으로 표시합니다."""
    import numpy as np
    local, local_mask = xy.copy(), mask.copy()
    for wrist in WRISTS:
        hand = slice(wrist, wrist + HAND_JOINTS)
        good = mask[..., hand] & mask[..., wrist:wrist + 1]
        relative = xy[..., hand, :] - xy[..., wrist:wrist + 1, :]
        local[..., hand, :] = np.where(good[..., None], relative, 0)
        local_mask[..., hand] = good
    return local, local_mask


def transform(features, variant):
    """기본 입력 (…, 30, 177)을 바꿉니다. add_wrists는 어깨 기준 양손목 위치와 마스크 6개를 더해 183개입니다."""
    import numpy as np
    x = _checked(features, variant)
    shape = x.shape[:-1]
    xy = x[..., :XY_VALUES].reshape(*shape, JOINTS, 2)
    mask = x[..., XY_VALUES:].astype(bool)
    if np.any(xy[~mask] != 0):
        raise ValueError('입력의 미검출 XY는 0이어야 합니다.')
    if variant == 'original':
        return x.copy()
    local, local_mask = _hands_from_wrist(xy, mask)
    blocks = [local.reshape(*shape, XY_VALUES), local_mask.astype(np.float32)]
    if variant == 'local_hands_keep_pose_add_wrists':
        wrist_mask = mask[..., WRISTS]
        wrists = np.where(wrist_mask[..., None], xy[..., WRISTS, :], 0)
        blocks += [wrists.reshape(*shape, 2 * len(WRISTS)), wrist_mask.astype(np.float32)]
    return np.concatenate(blocks, axis=-1).astype(np.float32)
