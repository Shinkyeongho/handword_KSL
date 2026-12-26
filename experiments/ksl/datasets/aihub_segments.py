"""검사를 통과한 AI Hub 영상에서 단어 구간의 원시 좌표만 잘라 저장합니다. 정규화와 학습은 하지 않습니다."""
import collections
import hashlib
import json
import math

from ..common.arrays import load_arrays
from ..common.files import read_json, write_json, write_rows
from ..common.folders import resolve_saved_path, stamp
from .aihub_keypoints import (JOINT_ORDER, JOINTS, attribute_names, frames_between, label_segment, numbered_files,
                              one_person, person_arrays)

SCHEMA = 'aihub-word-segment-v1'
REPORT_FIELDS = ['sequence_id', 'class_id', 'subject_code', 'angle', 'status', 'frames_total',
                 'frames_with_coordinate_file', 'missing_frame_slots', 'missing_indices_0based',
                 'npz_path', 'metadata_path', 'error']


def _checked_interval(row, segment):
    """라벨 구간이 사전 검사 때와 같은지 확인하고, 구간에 드는 프레임 번호를 돌려줍니다."""
    import numpy as np
    start, end, fps = float(segment['start']), float(segment['end']), float(row['fps'])
    count = int(row['video_frames_metadata'])
    if not all(math.isfinite(v) for v in (start, end, fps)) or not (0 <= start < end and fps > 0 and count > 0):
        raise ValueError('시간 구간 또는 FPS가 올바르지 않습니다.')
    if abs(start - float(row['label_start_seconds'])) > 1e-6 or abs(end - float(row['label_end_seconds'])) > 1e-6:
        raise ValueError('사전 검사 이후 라벨 구간이 변경됐습니다. 검사를 다시 실행하세요.')
    indices = np.asarray(frames_between(start, end, fps, count), dtype=np.int64)
    if len(indices) != int(row['interval_frames_expected']) or not len(indices):
        raise ValueError('사전 검사와 선택 프레임 수가 다릅니다.')
    return start, end, fps, indices


def _available_files(folder, stem):
    available = {}
    for number, path in numbered_files(folder, stem):
        if number in available:
            raise ValueError('같은 좌표 번호의 파일이 중복됩니다.')
        available[number] = path
    return available


def _empty_arrays(count):
    import numpy as np
    shapes = {'xy': (count, JOINTS, 2), 'confidence_2d': (count, JOINTS),
              'xyz': (count, JOINTS, 3), 'auxiliary_3d': (count, JOINTS)}
    arrays = {name: np.full(shape, np.nan, dtype=np.float32) for name, shape in shapes.items()}
    arrays['file_present'] = np.zeros(count, dtype=bool)
    return arrays


def _read_interval(indices, available, digest):
    """구간의 좌표를 읽으며, 읽은 내용을 입력 해시(digest)에 더합니다. 없는 파일은 NaN으로 남깁니다."""
    arrays = _empty_arrays(len(indices))
    for slot, index in enumerate(map(int, indices)):
        digest.update(f'frame:{index}\n'.encode('ascii'))
        path = available.get(index)
        if path is None:
            digest.update(b'MISSING\n')
            continue
        raw = path.read_bytes()
        digest.update(raw)
        person = one_person(json.loads(raw.decode('utf-8-sig'))['people'], f'프레임 {index}: 사람 수 확인 필요')
        for name, values in person_arrays(person, f'프레임 {index}: {{group}} 좌표 형식 확인 필요').items():
            arrays[name][slot] = values
        arrays['file_present'][slot] = True
    return arrays


def _add_masks(arrays, indices, fps):
    """좌표가 유효한지 나타내는 마스크와 원본 프레임 번호·시각을 더합니다."""
    import numpy as np
    confidence = arrays['confidence_2d']
    arrays['valid_2d'] = np.isfinite(arrays['xy']).all(axis=2) & np.isfinite(confidence) & (confidence > 0)
    arrays['finite_3d'] = np.isfinite(arrays['xyz']).all(axis=2)
    arrays['source_frame_indices'] = indices
    arrays['source_times_seconds'] = indices / fps


def _check_missing(row, missing):
    previous = [int(index) for index in row['interval_missing_indices_0based'].split('|') if index]
    if missing != previous:
        raise ValueError('사전 검사 이후 누락 좌표가 변경됐습니다. 검사를 다시 실행하세요.')


def _can_reuse(target, checksum):
    """같은 입력으로 만든 결과가 이미 있으면 참입니다. 일부만 있거나 입력이 다르면 오류입니다."""
    meta_path = target.with_suffix('.json')
    if target.exists() != meta_path.exists():
        raise FileExistsError('이름이 같은 결과가 일부만 있습니다. 자동 덮어쓰기는 하지 않습니다.')
    if not target.exists():
        return False
    saved = read_json(meta_path)
    if saved.get('input_sha256') != checksum or saved.get('schema_version') != SCHEMA:
        raise ValueError('기존 결과와 입력 또는 스키마가 다릅니다. 별도 출력 폴더를 사용하세요.')
    return True


def _metadata(row, paths, segment, interval, arrays, checksum):
    video, folder, label_path = paths
    start, end, fps, _ = interval
    return {
        'schema_version': SCHEMA, 'sequence_id': video.stem,
        'class_id': row['preparation_class_id'], 'class_mapping_status': row['selection_status'],
        'source_word_code': row['code'], 'source_subject_code': row['subject_code'], 'angle': row['angle'],
        'signer_group': row['signer_group'], 'signer_identity_verified': False,
        'recording_group': row['recording_group'], 'split': 'unassigned',
        'source_video': str(video), 'source_label': str(label_path), 'source_keypoints': str(folder),
        'input_sha256': checksum, 'fps_from_preflight': fps,
        'label_start_seconds': start, 'label_end_seconds': end,
        'source_labels': attribute_names(segment),
        'joint_order': f'{JOINT_ORDER}; no face',
        'time_assumption': 'constant FPS and coordinate frame zero aligned to video frame zero; '
                           'not independently verified',
        'interval_rule': 'start <= frame_index / fps < end',
        'missing_policy': 'Retain source time slots. Missing coordinate files -> NaN arrays and false masks.',
        'valid_2d_definition': 'Finite XY and finite source 2D confidence > 0; '
                               'not a verified anatomical correctness mask',
        'finite_3d_definition': 'Finite XYZ only; NOT verified 3D detection confidence or correct tracking',
        'auxiliary_3d_note': 'Fourth original 3D value preserved; semantics unverified',
        'normalization': 'none', 'resampling': 'none', 'model_training': False,
        'frames_total': len(arrays['xy']), 'frames_with_coordinate_file': int(arrays['file_present'].sum()),
        'missing_source_frame_indices_0based': _missing(arrays),
        'shape_xy': list(arrays['xy'].shape), 'shape_xyz': list(arrays['xyz'].shape),
    }


def _missing(arrays):
    return arrays['source_frame_indices'][~arrays['file_present']].tolist()


def _verify_saved(target, arrays):
    import numpy as np
    saved = load_arrays(target)
    if set(saved) != set(arrays):
        raise ValueError('저장된 배열 이름이 다릅니다.')
    for name, expected in arrays.items():
        if not np.array_equal(saved[name], expected, equal_nan=True):
            raise ValueError(f'저장 후 비교 실패: {name}')


def build(row, output_root):
    """검사표의 한 줄로 배열과 설명 파일을 만들고, 결과표에 적을 항목을 돌려줍니다."""
    import numpy as np
    if row.get('status') not in ('checked', 'checked_with_warning'):
        raise ValueError('사전 검사 통과 또는 경고 후보만 처리할 수 있습니다.')
    paths = video, folder, label_path = [
        resolve_saved_path(row[name]) for name in ('video', 'tracking_folder', 'label_path')]
    label_bytes = label_path.read_bytes()
    segment = label_segment(json.loads(label_bytes.decode('utf-8-sig')), video, '라벨의 영상 이름이 다릅니다.',
                            '동작 구간 수가 한 개가 아닙니다.')
    interval = _checked_interval(row, segment)
    _, _, fps, indices = interval
    available = _available_files(folder, video.stem)
    digest = hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode('utf-8') + label_bytes)
    arrays = _read_interval(indices, available, digest)
    _add_masks(arrays, indices, fps)
    missing = _missing(arrays)
    _check_missing(row, missing)
    target = output_root / row['preparation_class_id'] / f'{video.stem}.npz'
    reused = _can_reuse(target, digest.hexdigest())
    if not reused:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        write_json(target.with_suffix('.json'), _metadata(row, paths, segment, interval, arrays, digest.hexdigest()))
    _verify_saved(target, arrays)
    return {
        'sequence_id': video.stem, 'class_id': row['preparation_class_id'],
        'subject_code': row['subject_code'], 'angle': row['angle'],
        'status': 'reused' if reused else 'created', 'frames_total': len(indices),
        'frames_with_coordinate_file': int(arrays['file_present'].sum()), 'missing_frame_slots': len(missing),
        'missing_indices_0based': '|'.join(map(str, missing)),
        'npz_path': str(target.resolve()), 'metadata_path': str(target.with_suffix('.json').resolve()), 'error': '',
    }


def build_all(rows, output):
    """검사표 전체를 처리합니다. 실패한 줄은 이유를 남기고 다음 줄로 넘어갑니다."""
    output.mkdir(parents=True, exist_ok=True)
    report = output / f'segment_report_{stamp()}.csv'
    results = []
    for index, row in enumerate(rows, 1):
        try:
            item = build(row, output)
        except Exception as exc:
            item = {'sequence_id': resolve_saved_path(row['video']).stem, 'class_id': row['preparation_class_id'],
                    'subject_code': row['subject_code'], 'angle': row['angle'], 'status': 'failed', 'error': str(exc)}
        results.append(item)
        print(f"[{index}/{len(rows)}] {item['sequence_id']}: {item['status']}", flush=True)
        write_rows(report, results, REPORT_FIELDS)
    summary = _summary(results, report)
    write_json(report.with_suffix('.json'), summary, allow_nan=True)
    return report, summary


def _summary(results, report):
    counts = collections.Counter(item['status'] for item in results)
    done = [item for item in results if item['status'] != 'failed']
    return {'input_sequences': len(results), 'success': counts['created'] + counts['reused'],
            'failed': counts['failed'], 'created': counts['created'], 'reused': counts['reused'],
            'missing_frame_slots_preserved': sum(item.get('missing_frame_slots', 0) for item in done),
            'successful_by_class': dict(collections.Counter(item['class_id'] for item in done)),
            'report': str(report.resolve()),
            'scope': 'Raw word intervals only. No normalization, 30-frame conversion, data split or model training.'}
