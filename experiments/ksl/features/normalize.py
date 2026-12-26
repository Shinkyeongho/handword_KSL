"""관절 위치를 어깨 중심과 어깨너비 기준으로 바꿔, 사람의 크기와 화면 위치 차이를 줄입니다."""
from ..landmarks import JOINTS, POSE_JOINTS, SHOULDERS, visible_shoulders

MIN_SHOULDER_PIXELS = 1.0
MAX_INVERSE_ERROR_PIXELS = 0.02


def _check_inputs(points, valid, visibility, width, height):
    if points.ndim != 3 or points.shape[1:] != (JOINTS, 3) or valid.shape != points.shape[:2] \
            or visibility.shape != (len(points), POSE_JOINTS):
        raise ValueError('좌표 또는 보조 정보 크기가 다릅니다.')
    if width <= 0 or height <= 0:
        raise ValueError('영상 크기가 올바르지 않습니다.')


def _inverse_error(xy, center, scale, pixels, mask):
    """정규화한 값을 픽셀로 되돌렸을 때의 가장 큰 차이입니다."""
    import numpy as np
    inverse = xy.astype(np.float64) * scale[:, None, None] + center[:, None, :]
    errors = np.linalg.norm(inverse - pixels, axis=2)[mask]
    if not errors.size:
        raise ValueError('정규화할 유효 관절이 없습니다.')
    maximum = float(errors.max())
    if maximum > MAX_INVERSE_ERROR_PIXELS:
        raise ValueError(f'복원 차이가 실험 허용값 0.02px를 넘었습니다: {maximum}')
    return maximum


def normalize(points, valid, visibility, width, height):
    """0~1 좌표를 정규화한 배열들과, 되돌렸을 때의 최대 차이(픽셀)를 돌려줍니다.

    어깨가 믿을 만하지 않은 프레임은 전체를 사용할 수 없음으로 표시합니다. z는 쓰지 않습니다.
    """
    import numpy as np
    _check_inputs(points, valid, visibility, width, height)
    pixels = points[:, :, :2].astype(np.float64) * np.array([width, height])
    shoulders = pixels[:, SHOULDERS]
    center = shoulders.mean(axis=1)
    scale = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    usable = valid[:, SHOULDERS].all(axis=1) & np.isfinite(shoulders).all(axis=(1, 2)) \
        & visible_shoulders(visibility) & (scale > MIN_SHOULDER_PIXELS)
    mask = valid & np.isfinite(pixels).all(axis=2) & usable[:, None]
    xy = np.full(pixels.shape, np.nan, dtype=np.float32)
    xy[usable] = ((pixels[usable] - center[usable, None, :]) / scale[usable, None, None]).astype(np.float32)
    xy[~mask] = np.nan
    error = _inverse_error(xy, center, scale, pixels, mask)
    return {'normalized_xy': xy, 'joint_mask': mask, 'normalizable_frame': usable,
            'shoulder_center_pixels': center, 'shoulder_width_pixels': scale}, error
