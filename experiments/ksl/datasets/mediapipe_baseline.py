"""배치로 만든 124개 결과를 검사해 하나의 학습 배열로 모읍니다. 분할은 AI Hub 기준선의 것을 그대로 씁니다."""
from collections import Counter

from ..common.arrays import load_arrays, save_arrays
from ..common.files import read_json, sha256_file, write_json, write_rows
from ..common.folders import latest, resolve_saved_path
from ..features.model_input import BASE_SHAPE, join_features, missing_hands
from ..features.resample import MODEL_FRAMES
from ..landmarks import JOINTS, finite_joints, no_hand_joint
from ..models.versions import BASE_V1
from ..vocabulary import SPLITS
from .normalized import SELECTED_SCHEMA
from .splits import groups_of, overlapping, splits_without_all_classes

SAMPLES = 124
DONE = ('created', 'reused')
LIMITATIONS = ['No quality-based exclusions; source tracking errors retained with masks where unavailable.',
               'Masks do not flag incorrect but finite landmarks, including user-reported sleep_v2 frames 51/52.',
               'Existing exploratory test set has already been inspected; not a new blind evaluation.',
               'Eight provisional classes, no unknown class, no live app evaluation.']


def latest_full_batch(folder):
    """124개를 모두 끝낸 가장 최근 배치 결과표입니다."""
    def complete(path):
        report = read_json(path)
        return report.get('scope') == 'all' and report['planned'] == report['processed'] == SAMPLES \
            and len(report['results']) == SAMPLES and all(row['status'] in DONE for row in report['results'])
    reports = [path for path in folder.glob('batch_*.json') if complete(path)]
    if not reports:
        raise ValueError('완료된 전체 124개 배치 보고서가 없습니다.')
    return latest(reports)


class PreviousSplit:
    """AI Hub 기준선의 표본 순서, 정답, 분할, 촬영 코드 그룹입니다."""

    def __init__(self, folder):
        self.path = folder / 'dataset.npz'
        self.classes = read_json(folder / 'preprocessing.json')['class_names']
        data = load_arrays(self.path)
        self.ids, self.splits, self.groups, self.labels = (
            data[name] for name in ('sequence_id', 'split', 'subject_group', 'y'))
        if len(set(self.ids.tolist())) != SAMPLES or len(self.ids) != SAMPLES:
            raise ValueError('기존 124개 분할을 확인하세요.')

    def check_row(self, index, row):
        """배치 결과의 상태, 분류, 그룹이 기존 표본과 같은지 확인합니다."""
        if row['status'] not in DONE or row['class_id'] != self.classes[int(self.labels[index])] \
                or row['signer_group'] != str(self.groups[index]):
            raise ValueError(f'라벨·그룹·상태 불일치: {self.ids[index]}')

    def checked_groups(self):
        groups = groups_of(self.splits, self.groups)
        if overlapping(groups):
            raise ValueError('촬영 코드가 분할 사이에 중복됩니다.')
        if set(self.splits.tolist()) != set(SPLITS) \
                or splits_without_all_classes(self.splits, self.labels, len(self.classes)):
            raise ValueError('분할별 클래스 구성 불일치')
        return groups


def _checked_receipt(path, final):
    """완료 기록이 가리키는 파일들이 만들어진 뒤 바뀌지 않았는지 확인합니다."""
    receipt = read_json(path)
    if resolve_saved_path(receipt['final_npz']).resolve() != final:
        raise ValueError(f'완료 기록과 최종 파일이 다릅니다: {path.parent.name}')
    outputs = {}
    for name, expected in receipt['outputs_sha256'].items():
        output = resolve_saved_path(name)
        if not output.is_file() or sha256_file(output) != expected:
            raise ValueError(f'입력·출력 파일 변경: {name}')
        outputs[name] = output
    return list(outputs.values())


def _checked_arrays(path, meta):
    """30프레임 배열의 크기, 마스크, 시각이 서로 맞는지 확인하며 읽습니다."""
    import numpy as np
    if meta['schema_version'] != SELECTED_SCHEMA or sha256_file(path) != meta['output_sha256']:
        raise ValueError('최종 결과의 형식·해시 불일치')
    saved = load_arrays(path)
    xy, mask, zero = saved['normalized_xy'], saved['joint_mask'], saved['xy_zero_filled']
    frames, times = saved['source_frame_indices'], saved['timestamps_seconds']
    if xy.shape != (MODEL_FRAMES, JOINTS, 2) or mask.shape != (MODEL_FRAMES, JOINTS) or zero.shape != xy.shape:
        raise ValueError('배열 크기 불일치')
    if not np.array_equal(mask, finite_joints(xy)) or not np.isnan(xy[~mask]).all():
        raise ValueError('미검출 정보 불일치')
    if not np.array_equal(zero, np.where(mask[..., None], xy, 0)) or not np.isfinite(zero).all():
        raise ValueError('0 채움 정보 불일치')
    if frames.shape != (MODEL_FRAMES,) or times.shape != (MODEL_FRAMES,) or not np.isfinite(times).all() \
            or np.any(np.diff(frames) < 0) or np.any(np.diff(times) < 0):
        raise ValueError('원본 시각·프레임 순서 불일치')
    return saved


def _only_output(outputs, folder):
    matches = [path for path in outputs if folder in path.parts]
    if len(matches) != 1:
        raise ValueError('진단 파일 경로를 특정할 수 없습니다.')
    return read_json(matches[0])['frames']


def _word_detections(outputs, frames):
    """고른 구간 안에서 손이 0개, 1개인 프레임과 배정을 보류한 프레임을 셉니다."""
    raw = _only_output(outputs, 'raw_hand_diagnostics')
    pilot = _only_output(outputs, 'hand_tracking_pilot')
    first, last = int(frames[0]) + 1, int(frames[-1]) + 1
    pairs = [(len(r['detections']), len(p['assignments'])) for r, p in zip(raw, pilot)
             if first <= r['frame_number'] <= last]
    return {'raw_zero_hands_word_frames': sum(found == 0 for found, _ in pairs),
            'raw_one_hand_word_frames': sum(found == 1 for found, _ in pairs),
            'unassigned_detection_word_frames': sum(assigned < found for found, assigned in pairs)}


def _read_sample(index, row, previous, batch_folder):
    """표본 하나의 (배열, 품질 기록, 출처 기록)입니다."""
    sequence = str(previous.ids[index])
    previous.check_row(index, row)
    path = resolve_saved_path(row['final_npz']).resolve()
    receipt_path = batch_folder / sequence / 'complete.json'
    outputs = _checked_receipt(receipt_path, path)
    meta = read_json(path.with_suffix('.json'))
    saved = _checked_arrays(path, meta)
    mask = saved['joint_mask']
    left, right = missing_hands(mask)
    quality = {
        'sequence_id': sequence, 'class_id': row['class_id'], 'subject_group': str(previous.groups[index]),
        'split': str(previous.splits[index]), 'word_frames': meta['summary']['input_word_frames'],
        'normalizable_selected_frames': int(saved['normalizable_frame'].sum()),
        **_word_detections(outputs, saved['source_frame_indices']),
        'selected_left_hand_missing': left, 'selected_right_hand_missing': right,
        'selected_both_hands_missing': int(no_hand_joint(mask).sum()), 'source_npz': str(path)}
    source = {'sequence_id': sequence, 'source_npz': str(path), 'source_sha256': sha256_file(path),
              'receipt_sha256': sha256_file(receipt_path)}
    return saved, quality, source


def _dataset(previous, samples):
    import numpy as np
    arrays = {'X': np.stack([join_features(s['xy_zero_filled'], s['joint_mask']) for s in samples]).astype(np.float32),
              'joint_mask': np.stack([s['joint_mask'] for s in samples]),
              'y': previous.labels, 'split': previous.splits, 'subject_group': previous.groups,
              'sequence_id': previous.ids,
              'sampled_source_frame_indices': np.stack([s['source_frame_indices'] for s in samples]),
              'sampled_source_times_seconds': np.stack([s['timestamps_seconds'] for s in samples])}
    if arrays['X'].shape != (SAMPLES, *BASE_SHAPE) or not np.isfinite(arrays['X']).all():
        raise ValueError('기준선 배열 크기·유효성 불일치')
    return arrays


def _spec(classes):
    return {'preprocessing_version': BASE_V1, 'class_names': classes, 'input_shape': list(BASE_SHAPE),
            'feature_order': '118 normalized XY values (59 joints) followed by 59 availability masks; '
                             'NOT 177 raw XYZ values',
            'z_policy': 'Excluded from this experimental baseline; raw XYZ retained separately',
            'split_policy': 'Reuse exact sequence labels, source-code groups and split from original AIHub baseline',
            'mask_semantics': 'Finite-coordinate availability, not localization correctness; '
                              'mask appended with weight 1',
            'sampling': 'Nearest 30 in label interval; no interpolation', 'unknown_class': False,
            'production_contract_change': False}


def build_baseline(data_root, batch_path, output):
    """학습 배열, 품질표, 처리 규칙, 요약을 저장하고 요약을 돌려줍니다."""
    previous = PreviousSplit(data_root / 'aihub_baseline_v1')
    results = {row['sequence_id']: row for row in read_json(batch_path)['results']}
    if len(results) != SAMPLES or set(results) != set(previous.ids.tolist()):
        raise ValueError('기존 실험과 배치의 표본 구성이 다릅니다.')
    samples, quality, sources = zip(*(
        _read_sample(index, results[str(sequence)], previous, data_root / 'mediapipe_batch_v1')
        for index, sequence in enumerate(previous.ids)))
    groups = previous.checked_groups()
    arrays = _dataset(previous, samples)
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'dataset.npz'
    save_arrays(target, arrays, '재읽기 불일치: {name}', nan_equal=False)
    write_rows(output / 'quality_report.csv', quality)
    write_json(output / 'preprocessing.json', _spec(previous.classes), allow_nan=True)

    def count(condition):
        return sum(condition(row) for row in quality)

    summary = {
        'samples': SAMPLES, 'shape': list(arrays['X'].shape),
        'split_counts': dict(Counter(previous.splits.tolist())),
        'groups': {name: sorted(members) for name, members in groups.items()},
        'samples_with_any_unassigned_word_detection': count(lambda r: r['unassigned_detection_word_frames'] > 0),
        'samples_with_any_selected_hand_missing':
            count(lambda r: r['selected_left_hand_missing'] > 0 or r['selected_right_hand_missing'] > 0),
        'samples_with_all_selected_frames_normalizable':
            count(lambda r: r['normalizable_selected_frames'] == MODEL_FRAMES),
        'batch_report': str(batch_path), 'batch_sha256': sha256_file(batch_path),
        'original_split_sha256': sha256_file(previous.path), 'dataset_sha256': sha256_file(target),
        'source_files': list(sources), 'training': False, 'limitations': LIMITATIONS}
    write_json(output / 'preparation_summary.json', summary, allow_nan=True)
    return summary
