"""저장한 177개 원시 좌표를 어깨 기준으로 정규화하는 단계와, 30프레임을 고르는 단계입니다."""
from ..common.arrays import load_arrays, save_arrays
from ..common.files import read_json, sha256_file, write_json
from ..common.folders import KSL_DATA, new_run_folder, resolve_saved_path
from ..features.model_input import missing_hands, unavailable_counts
from ..features.normalize import normalize
from ..features.resample import MODEL_FRAMES, select_frames
from ..landmarks import JOINTS, MIN_VISIBILITY, finite_joints
from ..review.coordinates import ASSIGNED_SCHEMA
from ..vision.video import opened, video_info

NORMALIZED_SCHEMA = 'mediapipe59-xy-shoulder-pilot-v1'
SELECTED_SCHEMA = 'mediapipe59-xy-nearest30-pilot-v1'
NORMALIZED_FOLDER = KSL_DATA / 'normalized_xy_pilot'
SELECTED_FOLDER = KSL_DATA / 'xy30_pilot'
RELOAD_ERROR = '재읽기 불일치: {name}'


def _load_checked(path, schema, hash_key, message):
    """설명 파일의 형식과 해시가 맞는 배열만 읽습니다."""
    meta = read_json(path.with_suffix('.json'))
    source_hash = sha256_file(path)
    if meta.get('schema_version') != schema or source_hash != meta[hash_key]:
        raise ValueError(message)
    return meta, source_hash, load_arrays(path)


def _normalized_summary(arrays, error):
    word, mask = arrays['word_interval_mask'], arrays['joint_mask']
    left, right = missing_hands(mask[word])
    return {'frames_total': len(mask), 'joints_per_frame': JOINTS, 'xy_values_per_frame': 2 * JOINTS,
            'word_frames': int(word.sum()),
            'normalizable_word_frames': int(arrays['normalizable_frame'][word].sum()),
            'word_left_hand_missing_frames': left, 'word_right_hand_missing_frames': right,
            'max_inverse_difference_pixels': error}


def normalize_file(path):
    """좌표 파일 하나를 정규화해 새 폴더에 저장하고 (요약, 배열 크기, 저장 경로)를 돌려줍니다."""
    import numpy as np
    meta, source_hash, raw = _load_checked(path, ASSIGNED_SCHEMA, 'array_sha256', '원본 좌표 형식 또는 해시를 확인하세요.')
    points = raw['coordinates'].reshape(-1, JOINTS, 3)
    if not np.array_equal(raw['landmark_valid'], finite_joints(points)):
        raise ValueError('원본 검출 마스크가 좌표와 다릅니다.')
    video = resolve_saved_path(meta['source_video'])
    if sha256_file(video) != meta['video_sha256']:
        raise ValueError('원본 영상이 변경됐습니다.')
    with opened(video, '영상 크기를 확인할 수 없습니다.') as capture:
        info = video_info(capture)
    arrays, error = normalize(points, raw['landmark_valid'], raw['pose_visibility'], info.width, info.height)
    arrays.update({name: raw[name] for name in ('source_frame_indices', 'timestamps_seconds', 'word_interval_mask')})
    summary = _normalized_summary(arrays, error)
    output = new_run_folder(NORMALIZED_FOLDER) / f'{path.stem}.npz'
    save_arrays(output, arrays, RELOAD_ERROR)
    if sha256_file(path) != source_hash:
        raise ValueError('작업 중 원본 좌표가 변경됐습니다.')
    write_json(output.with_suffix('.json'), {
        'schema_version': NORMALIZED_SCHEMA, 'source_coordinates': str(path), 'source_sha256': source_hash,
        'source_metadata_sha256': sha256_file(path.with_suffix('.json')),
        'video_width': info.width, 'video_height': info.height,
        'joint_order': meta['landmark_order'], 'coordinate_order': '59 joints, xy only; shape(T,59,2)',
        'center': 'Per-frame midpoint of MediaPipe Pose[11,12], in pixels',
        'scale': 'Per-frame Euclidean shoulder width in pixels; aspect ratio accounted for',
        'shoulder_gate': {'visibility_min': MIN_VISIBILITY, 'width_pixels_min_exclusive': 1.0,
                          'validated_for_classification': False},
        'missing_policy': 'NaN plus joint_mask; invalid shoulder reference makes whole frame unavailable; '
                          'no interpolation or forward filling',
        'z_policy': 'Not included in this XY experiment; all original xyz preserved in source NPZ. '
                    'No common hand/pose z origin assumed.',
        'resampling': 'none', 'training': False, 'production_contract_change': False, 'summary': summary,
        'output_sha256': sha256_file(output), 'save_reload_verified': True})
    return summary, arrays['normalized_xy'].shape, output


def select_file(path, output_root):
    """정규화한 파일 하나에서 30프레임을 골라 저장하고 (요약, 배열 크기, 저장 경로)를 돌려줍니다."""
    import numpy as np
    meta, source_hash, data = _load_checked(path, NORMALIZED_SCHEMA, 'output_sha256', '정규화 형식 또는 해시가 다릅니다.')
    result, word = select_frames(data)
    frames = result['source_frame_indices']
    summary = {'input_total_frames': len(data['normalized_xy']), 'input_word_frames': len(word),
               'output_frames': MODEL_FRAMES, 'distinct_selected_frames': int(len(np.unique(frames))),
               'normalizable_selected_frames': int(result['normalizable_frame'].sum()),
               'before_selection': unavailable_counts(data['joint_mask'][word]),
               'after_selection': unavailable_counts(result['joint_mask']),
               'selected_source_frames_1based': (frames + 1).tolist()}
    output = new_run_folder(output_root) / f'{path.stem}.npz'
    save_arrays(output, result, RELOAD_ERROR)
    if sha256_file(path) != source_hash:
        raise ValueError('원본 정규화 파일이 변경됐습니다.')
    write_json(output.with_suffix('.json'), {
        'schema_version': SELECTED_SCHEMA, 'source_normalized': str(path), 'source_sha256': source_hash,
        'source_metadata_sha256': sha256_file(path.with_suffix('.json')), 'output_sha256': sha256_file(output),
        'sampling': '단어 구간의 처음부터 끝까지 균등한 30개 위치를 np.rint로 가장 가까운 원본 행에 대응. '
                    '30프레임보다 짧으면 같은 행을 반복 선택.',
        'missing_policy': '원래 NaN 좌표와 마스크 보존. 별도의 xy_zero_filled는 반드시 joint_mask와 함께 사용. '
                          '미검출 좌표 복원 없음.',
        'timing_policy': '원본 프레임 번호와 시각 보존. 선택 결과는 고정 30FPS 영상이 아님.',
        'z_policy': meta['z_policy'], 'training': False, 'production_contract_change': False,
        'summary': summary, 'save_reload_verified': True})
    return summary, result['normalized_xy'].shape, output
