"""저장해 둔 손·상체 좌표로 새 손 배정 규칙(v2)의 학습 배열을 다시 만듭니다. 영상 추론은 하지 않습니다."""
from collections import Counter
from pathlib import Path

from ..common.arrays import load_arrays, save_arrays
from ..common.files import read_json, sha256_file, write_json, write_rows
from ..common.folders import resolve_saved_path
from ..features.model_input import BASE_SHAPE, join_features, missing_hands
from ..features.normalize import normalize
from ..features.resample import select_frames
from ..hands.assignment import assign
from ..hands.joints import assemble_hands
from ..landmarks import BOTH_HANDS, JOINTS, finite_joints
from ..models.code_identity import ASSIGNMENT_FILE
from ..models.versions import BASE_V1, BASE_V2
from .mediapipe_baseline import SAMPLES

ASSIGNMENT_SETTINGS = {'max_gap': 5, 'max_distance': 0.25, 'min_margin': 0.04, 'label_score_min': 0.7}
PROGRESS_SAMPLES = 20


def read_checked(path, expected):
    """기록해 둔 해시와 같은 파일만 받아들입니다. 폴더를 옮기기 전 경로면 지금 위치에서 읽습니다."""
    path = resolve_saved_path(path)
    if sha256_file(path) != expected:
        raise ValueError(f'입력 파일 해시 불일치: {path}')
    return path


class StoredStages:
    """최종 30프레임 파일에서 정규화 → 177개 좌표 → 원시 손 검출로 거슬러 올라가며 해시를 확인합니다."""

    def __init__(self, entry):
        self.final = read_checked(entry['source_npz'], entry['source_sha256'])
        normalized, _ = self._previous(self.final, 'source_normalized')
        self.combined, meta = self._previous(normalized, 'source_coordinates')
        self.width, self.height = meta['video_width'], meta['video_height']
        combined_meta = read_json(self.combined.with_suffix('.json'))
        inputs = [(path, expected) for path, expected in combined_meta['inputs_sha256'].items()
                  if 'raw_hand_diagnostics' in Path(path).parts]
        if len(inputs) != 1:
            raise ValueError('원시 손 검출 파일을 특정할 수 없습니다.')
        self.raw_path = read_checked(*inputs[0])
        self.raw = read_json(self.raw_path)
        if self.raw['video_sha256'] != combined_meta['video_sha256']:
            raise ValueError('손·상체의 원본 영상이 다릅니다.')

    @staticmethod
    def _previous(path, key):
        """path를 만들 때 쓴 앞 단계의 파일과, path의 설명을 돌려줍니다."""
        meta = read_json(path.with_suffix('.json'))
        source = read_checked(meta[key], meta['source_sha256'])
        read_checked(source.with_suffix('.json'), meta['source_metadata_sha256'])
        return source, meta

    def provenance(self, sequence):
        return {'sequence_id': sequence, 'raw_path': str(self.raw_path), 'raw_sha256': sha256_file(self.raw_path),
                'pose_source_npz': str(self.combined), 'pose_source_sha256': sha256_file(self.combined),
                'original_final_npz': str(self.final), 'original_final_sha256': sha256_file(self.final)}


def reassign(stages):
    """손만 v2 규칙으로 다시 배정하고, 나머지 처리는 그대로 해서 30프레임을 고릅니다."""
    import numpy as np
    rows = assign(stages.raw['frames'], stages.height / stages.width, 'v2')
    hands, _ = assemble_hands(stages.raw['frames'], rows)
    stored = load_arrays(stages.combined)
    points = stored['coordinates'].reshape(-1, JOINTS, 3).copy()
    if len(points) != len(hands):
        raise ValueError('손·상체 프레임 수 불일치')
    points[:, BOTH_HANDS] = hands
    arrays, _ = normalize(points, finite_joints(points), stored['pose_visibility'], stages.width, stages.height)
    arrays.update({name: np.asarray(stored[name])
                   for name in ('source_frame_indices', 'timestamps_seconds', 'word_interval_mask')})
    return select_frames(arrays)[0]


def _check_same_selection(selected, old, index):
    import numpy as np
    if not np.array_equal(selected['source_frame_indices'], old['sampled_source_frame_indices'][index]):
        raise ValueError('선택 프레임 번호가 바뀌었습니다.')
    if not np.array_equal(selected['timestamps_seconds'], old['sampled_source_times_seconds'][index]):
        raise ValueError('선택 시각이 바뀌었습니다.')


def _quality_row(old, index, mask, classes):
    before, after = missing_hands(old['joint_mask'][index]), missing_hands(mask)
    return {'sequence_id': str(old['sequence_id'][index]), 'class_id': classes[int(old['y'][index])],
            'split': str(old['split'][index]), 'subject_group': str(old['subject_group'][index]),
            'before_left_missing': before[0], 'before_right_missing': before[1],
            'after_left_missing': after[0], 'after_right_missing': after[1],
            'net_hand_frame_gain': sum(before) - sum(after)}


def _summary(original_path, dataset, old, quality, sources):
    gains = [row['net_hand_frame_gain'] for row in quality]
    return {'samples': SAMPLES, 'source_dataset_sha256': sha256_file(original_path),
            'dataset_sha256': sha256_file(dataset), 'split_counts': dict(Counter(old['split'].tolist())),
            'samples_with_more_hand_observations': sum(gain > 0 for gain in gains),
            'samples_with_fewer_hand_observations': sum(gain < 0 for gain in gains),
            'net_hand_frame_gain': sum(gains), 'sources': sources,
            'new_mediapipe_inference': False, 'training': False, 'original_dataset_changed': False,
            'limitations': ['보존한 좌표 증가가 좌표 정확도나 분류 성능 향상을 보장하지 않음.',
                            '공간 정규화·동작 구간·선택 프레임·촬영 코드 분할을 유지하고 손 배정만 변경함.',
                            '학습과 새 영상 예측 양쪽에 같은 버전을 적용해야 하며 아직 기존 예측 도구에는 연결하지 않음.']}


def build_baseline(original, output):
    """새 배정 규칙의 학습 배열과 전후 비교표를 저장하고 (배열 크기, 요약)을 돌려줍니다."""
    import numpy as np
    original_summary = read_json(original / 'preparation_summary.json')
    spec = read_json(original / 'preprocessing.json')
    if spec['preprocessing_version'] != BASE_V1:
        raise ValueError('기존 데이터 버전을 확인하세요.')
    original_path = read_checked(original / 'dataset.npz', original_summary['dataset_sha256'])
    old = load_arrays(original_path)
    entries = {row['sequence_id']: row for row in original_summary['source_files']}
    if len(entries) != SAMPLES or len(old['X']) != SAMPLES:
        raise ValueError('기존124개 목록을 확인하세요.')
    features, masks, quality, sources = [], [], [], []
    for index, sequence in enumerate(map(str, old['sequence_id'])):
        stages = StoredStages(entries[sequence])
        selected = reassign(stages)
        _check_same_selection(selected, old, index)
        features.append(join_features(selected['xy_zero_filled'], selected['joint_mask']))
        masks.append(selected['joint_mask'])
        quality.append(_quality_row(old, index, selected['joint_mask'], spec['class_names']))
        sources.append(stages.provenance(sequence))
        if (index + 1) % PROGRESS_SAMPLES == 0:
            print(f'저장된 좌표로 새 배정 구성: {index + 1}/{SAMPLES}', flush=True)
    arrays = {**old, 'X': np.stack(features).astype(np.float32), 'joint_mask': np.stack(masks)}
    if arrays['X'].shape != (SAMPLES, *BASE_SHAPE) or not np.isfinite(arrays['X']).all():
        raise ValueError('새 기준선 배열 검증 실패')
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / 'dataset.npz'
    save_arrays(dataset, arrays, '저장 후 재읽기 불일치: {name}', nan_equal=False)
    write_json(output / 'preprocessing.json', {
        **spec, 'preprocessing_version': BASE_V2, 'source_preprocessing_version': spec['preprocessing_version'],
        'assignment_version': 'single-label-restart-shadow-v2',
        'assignment_script_sha256': sha256_file(ASSIGNMENT_FILE),
        'assignment_settings': ASSIGNMENT_SETTINGS, 'production_contract_change': False}, allow_nan=True)
    write_rows(output / 'quality_comparison.csv', quality)
    summary = _summary(original_path, dataset, old, quality, sources)
    write_json(output / 'preparation_summary.json', summary, allow_nan=True)
    return arrays['X'].shape, summary
