"""단어 구간에서 30프레임을 고릅니다. 좌표를 섞거나 빈 곳을 채우지 않습니다."""
from ..landmarks import JOINTS, finite_joints

MODEL_FRAMES = 30
FRAME_KEYS = ('word_interval_mask', 'normalizable_frame', 'source_frame_indices', 'timestamps_seconds')
SELECTED_KEYS = ('normalized_xy', 'joint_mask', 'normalizable_frame', 'source_frame_indices', 'timestamps_seconds')


def nearest_positions(count, wanted=MODEL_FRAMES):
    """처음과 끝을 포함해 고르게 나눈 위치에서 가장 가까운 번호를 고릅니다. 짧으면 같은 번호가 반복됩니다."""
    import numpy as np
    return np.rint(np.linspace(0, count - 1, wanted)).astype(np.int64)


def _check_arrays(data):
    import numpy as np
    xy, mask = data['normalized_xy'], data['joint_mask']
    count = len(xy)
    if xy.shape != (count, JOINTS, 2) or mask.shape != (count, JOINTS) or mask.dtype != np.bool_:
        raise ValueError('좌표 또는 검출 마스크 크기·형식이 다릅니다.')
    if not np.array_equal(mask, finite_joints(xy)) or not np.isnan(xy[~mask]).all():
        raise ValueError('좌표와 미검출 마스크가 일치하지 않습니다.')
    for key in FRAME_KEYS:
        if data[key].shape != (count,):
            raise ValueError(f'프레임 수 불일치: {key}')
    if data['word_interval_mask'].dtype != np.bool_:
        raise ValueError('단어 구간 마스크는 불리언이어야 합니다.')
    if not np.isfinite(data['timestamps_seconds']).all():
        raise ValueError('프레임 시각에 비정상 값이 있습니다.')
    if np.any(np.diff(data['source_frame_indices']) <= 0) or np.any(np.diff(data['timestamps_seconds']) <= 0):
        raise ValueError('원본 프레임 번호 또는 시각이 증가하지 않습니다.')


def _word_rows(data):
    import numpy as np
    word = np.flatnonzero(data['word_interval_mask'])
    if not len(word):
        raise ValueError('단어 구간이 비어 있습니다.')
    if len(word) > 1 and np.any(np.diff(word) != 1):
        raise ValueError('단어 구간이 연속적이지 않습니다.')
    return word


def select_frames(data, count=MODEL_FRAMES):
    """고른 프레임의 배열과 단어 구간의 행 번호를 돌려줍니다.

    xy_zero_filled는 없는 좌표를 0으로 바꾼 배열이라 반드시 joint_mask와 함께 사용합니다.
    """
    import numpy as np
    _check_arrays(data)
    word = _word_rows(data)
    positions = nearest_positions(len(word), count)
    selected = word[positions]
    result = {key: data[key][selected].copy() for key in SELECTED_KEYS}
    result.update(selected_input_row_indices=selected, selected_word_row_indices=positions)
    result['xy_zero_filled'] = np.where(
        result['joint_mask'][..., None], result['normalized_xy'], 0).astype(np.float32)
    if not np.isfinite(result['xy_zero_filled']).all():
        raise ValueError('0 채움 배열에 비정상 값이 있습니다.')
    if result['normalized_xy'].shape != (count, JOINTS, 2):
        raise ValueError('30프레임 크기가 올바르지 않습니다.')
    return result, word
