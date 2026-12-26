"""라벨 압축 파일에서 단어 하나의 시간 구간을 찾아 그 구간의 좌표만 저장합니다."""
import io
import json
import tarfile
import zipfile

from ..common.arrays import save_arrays
from ..common.files import write_json
from ..vision.video import opened, usable_fps, video_info
from .aihub_keypoints import JOINT_ORDER, attribute_names, load_frames, person_arrays

SCHEMA = 'aihub-word-clip-v1'


def read_label(tar_path, stem):
    """TAR 안의 ZIP을 풀지 않고 메모리에서 읽어, 이 영상의 라벨을 찾습니다."""
    suffix = f'/{stem}_morpheme.json'
    with tarfile.open(tar_path) as archive:
        members = [m for m in archive.getmembers() if m.isfile() and 'morpheme.zip' in m.name]
        if len(members) != 1:
            raise ValueError('라벨 ZIP이 한 개 들어 있는 TAR인지 확인하세요.')
        with archive.extractfile(members[0]) as stream:
            contents = io.BytesIO(stream.read())
    with zipfile.ZipFile(contents) as labels:
        matches = [name for name in labels.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f'해당 영상의 라벨이 정확히 한 개 필요합니다: {matches}')
        return json.loads(labels.read(matches[0]).decode('utf-8-sig')), matches[0]


def _word_times(label, video, word):
    import numpy as np
    if label['metaData']['name'] != video.name:
        raise ValueError('라벨의 영상 이름이 입력 영상과 다릅니다.')
    segments = [segment for segment in label['data'] if word in attribute_names(segment)]
    if len(segments) != 1:
        raise ValueError(f'선택한 단어 구간이 정확히 한 개 필요합니다. 발견: {len(segments)}')
    start, end = float(segments[0]['start']), float(segments[0]['end'])
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
        raise ValueError('라벨의 시작/종료 시각이 올바르지 않습니다.')
    return start, end


def _checked_info(video, frame_count, end):
    with opened(video, '영상 메타데이터를 읽을 수 없습니다.') as capture:
        info = video_info(capture)
    if not usable_fps(info.fps) or info.frames != frame_count:
        raise ValueError('영상 FPS 또는 영상/좌표 프레임 수를 확인하세요.')
    if end > info.frames / info.fps + 1 / info.fps:
        raise ValueError('라벨 종료 시각이 영상 범위를 벗어납니다.')
    return info


def _interval_arrays(frames, indices, times):
    import numpy as np
    people = [person_arrays(frames[index], f'좌표 형식 확인 필요: 프레임 {index + 1}, {{group}}', finite_3d=True)
              for index in indices]
    arrays = {name: np.stack([person[name] for person in people]) for name in people[0]}
    return {**arrays, 'source_frame_indices': indices, 'source_times_seconds': times[indices]}


def save_word_clip(video, keypoints, labels_tar, word, folder):
    """단어 구간의 좌표를 저장하고 (설명, 배열, 파일 경로)를 돌려줍니다."""
    import numpy as np
    label, label_member = read_label(labels_tar, video.stem)
    start, end = _word_times(label, video, word)
    frames = load_frames(keypoints, video.stem)
    info = _checked_info(video, len(frames), end)
    times = np.arange(info.frames, dtype=float) / info.fps
    indices = np.flatnonzero((times >= start) & (times < end))
    if not len(indices):
        raise ValueError('라벨 구간에 대응하는 프레임이 없습니다.')
    arrays = _interval_arrays(frames, indices, times)
    output = folder / f'{video.stem}.npz'
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('동일한 구간 결과가 이미 있습니다. 기존 결과를 먼저 확인하세요.')
    meta = {'schema_version': SCHEMA, 'label': word,
            'source_video': str(video), 'source_keypoints': str(keypoints.resolve()),
            'source_label_tar': str(labels_tar.resolve()), 'source_label_member': label_member,
            'video_fps': info.fps, 'label_start_seconds': start, 'label_end_seconds': end,
            'interval_rule': 'start <= frame_index / video_fps < end; '
                             'assumes constant frame rate and aligned frame zero',
            'selected_frames': len(indices), 'first_frame_1based': int(indices[0] + 1),
            'last_frame_1based': int(indices[-1] + 1),
            'joint_order': f'{JOINT_ORDER}; face omitted',
            'coordinate_note': 'AI Hub source values; NOT MediaPipe 177 features; no normalization or resampling',
            'auxiliary_3d_note': 'Fourth source value preserved without assuming its semantics',
            'split': 'unassigned', 'shape_xy': list(arrays['xy'].shape), 'shape_xyz': list(arrays['xyz'].shape)}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_arrays(output, arrays, '저장 후 배열 비교 실패: {name}')
    write_json(output.with_suffix('.json'), meta)
    return meta, arrays, output
