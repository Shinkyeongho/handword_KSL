"""저장된 모델 입력을 원래 좌표로 되돌려, 원본 좌표·프레임·마스크와 맞는지 확인합니다."""
from dataclasses import dataclass

from ..common.arrays import load_arrays
from ..common.files import read_json, read_rows, sha256_file
from ..common.folders import resolve_saved_path
from ..features.resample import MODEL_FRAMES, nearest_positions
from ..review.model_input import ModelInputView
from ..review.player import play
from ..vision.video import opened, video_info
from .aihub_baseline import UPPER_JOINTS, VERSION, shoulder_reference, upper_joint_mask

XY_VALUES = 2 * UPPER_JOINTS
MAX_DIFFERENCE_PIXELS = 0.02
SCOPE = ('Saved 30-step frame selection, mask and inverse XY normalization checked. Does NOT validate source '
         'keypoint/video alignment or recognition correctness.')
DISPLAY_NOTE = ('Both panels use the same selected source frame. The right panel inverses stored normalized XY using '
                'the corresponding raw shoulders. Frame stepping advances model steps, not every video frame.')


@dataclass(frozen=True)
class InputAudit:
    """확인한 결과와, 화면에 나란히 보여 줄 배열입니다."""
    report: dict
    original: object
    restored: object
    mask: object
    frame_ids: object
    times: object
    meta: dict


def _load_source(dataset, sequence):
    """학습 배열을 만든 원시 구간 파일이 그대로인지 확인하고 (배열, 메타데이터)를 읽습니다."""
    if read_json(dataset / 'preprocessing.json').get('preprocessing_version') != VERSION:
        raise ValueError('이 진단이 지원하지 않는 전처리 버전입니다.')
    rows = [row for row in read_rows(dataset / 'sample_manifest.csv') if row['sequence_id'] == sequence]
    if len(rows) != 1:
        raise ValueError('시퀀스가 목록에 없거나 중복됩니다.')
    raw_path = resolve_saved_path(rows[0]['source_npz'])
    if sha256_file(raw_path) != rows[0]['source_sha256']:
        raise ValueError('학습 입력 생성 이후 원시 구간 파일이 변경됐습니다.')
    meta_path = raw_path.with_suffix('.json')
    if sha256_file(meta_path) != rows[0]['metadata_sha256']:
        raise ValueError('원시 구간 메타데이터가 변경됐습니다.')
    return load_arrays(raw_path), read_json(meta_path)


def _load_model_input(dataset, sequence):
    """학습 배열에서 시퀀스 하나의 값만 꺼냅니다."""
    import numpy as np
    saved = load_arrays(dataset / 'dataset.npz')
    locations = np.flatnonzero(saved['sequence_id'] == sequence)
    if len(locations) != 1:
        raise ValueError('데이터 배열에서 시퀀스를 특정할 수 없습니다.')
    index = int(locations[0])
    return {name: saved[name][index] for name in ('X', 'joint_mask', 'sampled_source_frame_indices',
                                                  'sampled_source_times_seconds', 'split')}


def _check_selection(raw, saved, positions):
    import numpy as np
    x, mask = saved['X'], saved['joint_mask']
    if x.shape != (MODEL_FRAMES, XY_VALUES + UPPER_JOINTS) or mask.shape != (MODEL_FRAMES, UPPER_JOINTS):
        raise ValueError('저장된 모델 입력 배열 크기가 다릅니다.')
    same_frames = np.array_equal(saved['sampled_source_frame_indices'], raw['source_frame_indices'][positions])
    if not same_frames or not np.allclose(saved['sampled_source_times_seconds'],
                                          raw['source_times_seconds'][positions], atol=1e-9, rtol=0):
        raise ValueError('선택한 모델 프레임과 원본 프레임 시각 대응이 다릅니다.')
    if not np.array_equal(x[:, XY_VALUES:], mask.astype(x.dtype)):
        raise ValueError('모델의 마스크 특징과 관절 마스크가 다릅니다.')


def _restore(raw, saved, positions):
    """정규화를 거꾸로 계산해 (원본 좌표, 되돌린 좌표, 관절별 거리)를 만듭니다."""
    import numpy as np
    xy, mask = raw['xy'], saved['joint_mask']
    center, width, usable = shoulder_reference(xy, raw['valid_2d'])
    if not np.array_equal(mask, upper_joint_mask(xy, raw['valid_2d'], usable)[positions]):
        raise ValueError('저장된 마스크와 원시 좌표에서 계산한 마스크가 다릅니다.')
    normalized = saved['X'][:, :XY_VALUES].reshape(MODEL_FRAMES, UPPER_JOINTS, 2)
    restored = normalized * width[positions, None, None] + center[positions, None, :]
    original = xy[positions, :UPPER_JOINTS].copy()
    for points in (restored, original):
        points[~mask] = np.nan
    differences = np.linalg.norm(restored - original, axis=2)[mask]
    if not differences.size:
        raise ValueError('비교할 수 있는 유효 관절이 없습니다.')
    maximum = float(differences.max())
    if maximum > MAX_DIFFERENCE_PIXELS:
        raise ValueError(f'복원 좌표 차이가 실험 허용값0.02px보다 큽니다: {maximum}')
    return original, restored, differences


def audit(dataset, sequence):
    """시퀀스 하나를 확인합니다. 하나라도 맞지 않으면 오류로 알립니다."""
    raw, meta = _load_source(dataset, sequence)
    saved = _load_model_input(dataset, sequence)
    positions = nearest_positions(len(raw['xy']))
    _check_selection(raw, saved, positions)
    original, restored, differences = _restore(raw, saved, positions)
    mask, frame_ids = saved['joint_mask'], saved['sampled_source_frame_indices']
    times = saved['sampled_source_times_seconds']
    report = {
        'sequence_id': sequence, 'split': str(saved['split']), 'source_video': meta['source_video'],
        'model_steps': MODEL_FRAMES, 'source_frames_in_segment': len(raw['xy']),
        'source_frame_correspondence_matches': True, 'joint_mask_matches': True,
        'valid_joint_comparisons': int(mask.sum()), 'max_roundtrip_difference_pixels': float(differences.max()),
        'mean_roundtrip_difference_pixels': float(differences.mean()),
        'source_frames_1based': (frame_ids + 1).tolist(), 'source_times_seconds': times.tolist(),
        'scope': SCOPE, 'display_note': DISPLAY_NOTE}
    return InputAudit(report, original, restored, mask, frame_ids, times, meta)


def review_input(result):
    """원본 좌표와 되돌린 좌표를 같은 프레임 위에 나란히 보여 줍니다."""
    with opened(resolve_saved_path(result.meta['source_video']), '원본 영상을 열 수 없습니다.') as capture:
        fps = video_info(capture).fps
        if abs(fps - float(result.meta['fps_from_preflight'])) > 1e-4:
            raise ValueError('현재 영상 FPS가 사전 검사와 다릅니다.')
        play(capture, ModelInputView(result, fps))
