"""AI Hub 2D 단어 구간을 어깨 기준으로 정규화하고 30프레임으로 맞춰 학습 배열을 만듭니다.

MediaPipe 좌표로 만드는 모델 입력(177개 값)과는 다른 실험용 형식입니다.
"""
import collections

from ..common.arrays import load_arrays, save_arrays
from ..common.files import read_json, sha256_file, to_json, write_json, write_rows
from ..features.resample import MODEL_FRAMES, nearest_positions
from ..vocabulary import CLASSES, SPLITS, split_for
from .aihub_keypoints import JOINTS
from .aihub_segments import SCHEMA as SEGMENT_SCHEMA
from .splits import overlapping

VERSION = 'aihub-2d-upper50-nearest30-v1'
UPPER_JOINTS = 50           # 양손 42개와 BODY_25 상체 앞 8개
SHOULDERS = [44, 47]        # BODY_25의 오른쪽 어깨(2번)와 왼쪽 어깨(5번)
MIN_SHOULDER_PIXELS = 1.0


def shoulder_reference(xy, valid):
    """어깨 중심, 어깨 너비, 정규화할 수 있는 프레임을 돌려줍니다."""
    import numpy as np
    shoulders = xy[:, SHOULDERS, :]
    width = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    usable = valid[:, SHOULDERS].all(axis=1) & np.isfinite(shoulders).all(axis=(1, 2)) & (width > MIN_SHOULDER_PIXELS)
    return shoulders.mean(axis=1), width, usable


def upper_joint_mask(xy, valid, usable):
    import numpy as np
    upper = xy[:, :UPPER_JOINTS]
    return valid[:, :UPPER_JOINTS].astype(bool) & np.isfinite(upper).all(axis=2) & usable[:, None]


def preprocess(xy, valid):
    """(프레임, 67, 2) 좌표를 모델 입력 (30, 150)으로 바꿉니다. 150 = 관절 50개의 x, y와 마스크입니다."""
    import numpy as np
    if xy.ndim != 3 or xy.shape[1:] != (JOINTS, 2) or valid.shape != xy.shape[:2] or not len(xy):
        raise ValueError('원시 2D 배열 크기가 올바르지 않습니다.')
    center, width, usable = shoulder_reference(xy, valid)
    if not usable.any():
        raise ValueError('정규화할 수 있는 어깨 기준 프레임이 없습니다.')
    upper = xy[:, :UPPER_JOINTS, :].astype(np.float32, copy=True)
    mask = upper_joint_mask(xy, valid, usable)
    normalized = np.full_like(upper, np.nan)
    normalized[usable] = (upper[usable] - center[usable, None, :]) / width[usable, None, None]
    normalized[~mask] = np.nan
    positions = nearest_positions(len(xy))
    chosen_mask = mask[positions]
    filled = np.where(chosen_mask[:, :, None], normalized[positions], 0.0).astype(np.float32)
    features = np.concatenate([filled.reshape(MODEL_FRAMES, 2 * UPPER_JOINTS), chosen_mask.astype(np.float32)], axis=1)
    if not np.isfinite(features).all():
        raise ValueError('모델 입력에 비정상 수치가 있습니다.')
    return features, chosen_mask, positions, usable


def _checked_meta(path, seen):
    meta = read_json(path.with_suffix('.json'))
    if meta['schema_version'] != SEGMENT_SCHEMA or meta['angle'] != 'F':
        raise ValueError('이번 실험의 구간 스키마 또는 F 각도가 아닙니다.')
    if meta['class_id'] not in CLASSES:
        raise ValueError('이번 8개 임시 분류에 없는 클래스입니다.')
    if meta['sequence_id'] in seen:
        raise ValueError('중복 시퀀스입니다.')
    seen.add(meta['sequence_id'])
    group = f"REAL{int(meta['source_subject_code']):02d}"
    if meta['signer_group'] != group:
        raise ValueError('촬영 코드와 그룹이 일치하지 않습니다.')
    return meta, group


def _checked_arrays(path):
    import numpy as np
    data = load_arrays(path)
    xy, present, frame_ids = data['xy'], data['file_present'], data['source_frame_indices']
    if len(frame_ids) != len(xy) or len(present) != len(xy) or not np.all(np.diff(frame_ids) == 1):
        raise ValueError('원본 시간축 슬롯이 보존되지 않았습니다.')
    if not np.isnan(xy[~present]).all() or data['valid_2d'][~present].any():
        raise ValueError('누락 프레임의 NaN/마스크를 확인하세요.')
    return data


def _read_sample(path, seen):
    """단어 구간 파일 하나를 학습 배열 한 줄과 목록 한 줄로 바꿉니다."""
    meta, group = _checked_meta(path, seen)
    data = _checked_arrays(path)
    features, mask, positions, usable = preprocess(data['xy'], data['valid_2d'])
    arrays = {'X': features, 'joint_mask': mask,
              'sampled_source_frame_indices': data['source_frame_indices'][positions],
              'sampled_source_times_seconds': data['source_times_seconds'][positions]}
    return arrays, {
        'sequence_id': meta['sequence_id'], 'class_id': meta['class_id'],
        'label_index': CLASSES.index(meta['class_id']), 'subject_group': group,
        'split': split_for(meta['source_subject_code']), 'source_npz': str(path.resolve()),
        'source_sha256': sha256_file(path), 'metadata_sha256': sha256_file(path.with_suffix('.json')),
        'raw_frames': len(data['xy']), 'raw_missing_file_slots': int((~data['file_present']).sum()),
        'raw_normalizable_frames': int(usable.sum()),
        'sampled_frames_with_any_missing_joint': int((~mask.all(axis=1)).sum()),
    }


def _read_all(paths):
    """입력을 모두 읽습니다. 하나라도 문제가 있으면 조용히 빼지 않고 전체를 멈춥니다."""
    rows, samples, errors, seen = [], [], [], set()
    for path in paths:
        try:
            arrays, sample = _read_sample(path, seen)
            rows.append(arrays)
            samples.append(sample)
        except Exception as exc:
            errors.append({'path': str(path), 'error': str(exc)})
    if errors:
        print(to_json(errors))
        raise RuntimeError(f'{len(errors)}개 입력 확인 필요. 학습 배열은 저장하지 않았습니다.')
    return rows, samples


def groups_by_split(samples):
    """분할마다 촬영 코드 그룹을 모으고, 겹치는 그룹과 빠진 분류가 없는지 확인합니다."""
    groups = {name: {s['subject_group'] for s in samples if s['split'] == name} for name in SPLITS}
    if overlapping(groups):
        raise ValueError('촬영 코드 그룹이 분할 사이에 중복됩니다.')
    for split in SPLITS:
        if {s['class_id'] for s in samples if s['split'] == split} != set(CLASSES):
            raise ValueError(f'{split}에 8개 클래스가 모두 있지 않습니다.')
    return groups


def _dataset(rows, samples):
    import numpy as np
    return {'X': np.stack([row['X'] for row in rows]), 'joint_mask': np.stack([row['joint_mask'] for row in rows]),
            'y': np.asarray([s['label_index'] for s in samples], dtype=np.int64),
            **{name: np.asarray([s[name] for s in samples]) for name in ('split', 'subject_group', 'sequence_id')},
            **{name: np.stack([row[name] for row in rows])
               for name in ('sampled_source_frame_indices', 'sampled_source_times_seconds')}}


SPEC = {
    'preprocessing_version': VERSION, 'class_names': CLASSES,
    'representation': 'AI Hub 2D experimental baseline; not the 177-value MediaPipe serving interface',
    'joints': 'Left hand21, Right hand21, BODY_25 pose indices0..7 (8); total50',
    'body25_index_reference':
        'https://cmu-perceptual-computing-lab.github.io/openpose/web/html/doc/md_doc_02_output.html',
    'mapping_assumption': 'AI Hub pose25 fields use BODY_25 order; semantic mapping should be visually reviewed',
    'normalization': 'per-frame shoulder midpoint and Euclidean shoulder width in source pixel XY; '
                     'no fitted dataset statistics',
    'shoulder_indices_pose': [2, 5], 'shoulder_min_width_pixels': MIN_SHOULDER_PIXELS,
    'temporal': '30 evenly spaced positions, rounded to nearest source slot; no interpolation',
    'missing': 'If joint/reference unavailable, XY=0 at final model input and its joint_mask=0. Raw files untouched.',
    'features_per_frame': 150, 'feature_order': '50x2 normalized XY followed by50 joint-mask values',
    'data_split': {'train': ['REAL01..REAL10'], 'validation': ['REAL11', 'REAL12'], 'test': ['REAL13..REAL16']},
    'identity_caveat': 'Source codes are group identifiers; actual distinct-person identities not yet '
                       'independently verified.',
    'evaluation_caveat': 'Small exploratory holdout. No accuracy claim; further grouped evaluation and '
                         'independent camera data required.',
    'model_training': False,
}


def build_baseline(paths, output):
    """학습 배열, 표본 목록, 처리 규칙, 요약을 저장하고 (요약, 배열 파일 경로)를 돌려줍니다."""
    rows, samples = _read_all(paths)
    groups = groups_by_split(samples)
    output.mkdir(parents=True, exist_ok=True)
    arrays = _dataset(rows, samples)
    target = output / 'dataset.npz'
    save_arrays(target, arrays, '배열 저장 후 비교 실패: {name}', nan_equal=False)
    write_rows(output / 'sample_manifest.csv', samples)
    write_json(output / 'preprocessing.json', SPEC, allow_nan=True)
    count = collections.Counter
    summary = {'sequences': len(samples), 'shape_X': list(arrays['X'].shape),
               'split_counts': dict(count(s['split'] for s in samples)),
               'split_class_counts': {split: dict(count(s['class_id'] for s in samples if s['split'] == split))
                                      for split in SPLITS},
               'groups': {name: sorted(members) for name, members in groups.items()},
               'source_missing_file_slots': sum(s['raw_missing_file_slots'] for s in samples),
               'scope': 'Prepared features and source-code-group holdout only. '
                        'No model training or performance evaluation.'}
    write_json(output / 'preparation_summary.json', summary, allow_nan=True)
    return summary, target
