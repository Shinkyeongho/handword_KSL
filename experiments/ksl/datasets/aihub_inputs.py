"""고른 AI Hub 영상, 라벨 구간, 좌표 파일이 전처리에 쓸 수 있는 상태인지 검사합니다."""
import collections
import math

from ..common.files import read_json, sha256_file, write_json, write_rows
from ..common.folders import resolve_saved_path, stamp
from ..vision.video import opened, video_info
from .aihub_keypoints import (FIELDS_2D, all_numbers, attribute_names, frames_between, label_segment, numbered_files,
                              one_person)

RESULT_FIELDS = ['status', 'fps', 'video_frames_metadata', 'width', 'height', 'label_start_seconds',
                 'label_end_seconds', 'source_label_names', 'interval_first_frame_0based',
                 'interval_last_frame_0based', 'interval_frames_expected', 'interval_frames_available',
                 'interval_missing_indices_0based', 'warnings', 'error']


def _source_paths(row):
    video, folder, label = (resolve_saved_path(row[name]) for name in ('video', 'tracking_folder', 'label_path'))
    if not video.is_file() or not folder.is_dir() or not label.is_file():
        raise FileNotFoundError('영상 또는 좌표 폴더 또는 라벨 경로가 없습니다.')
    if row['angle'] != video.stem.rsplit('_', 1)[-1]:
        raise ValueError('목록의 각도와 파일명이 다릅니다.')
    return video, folder, label


def _word_segment(label_path, video):
    segment = label_segment(read_json(label_path, 'utf-8-sig'), video, '라벨의 영상 이름과 실제 파일명이 다릅니다.',
                            '단어 구간이 {count}개입니다. 구간 선택 검토가 필요합니다.')
    start, end = float(segment['start']), float(segment['end'])
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise ValueError('라벨 시작/종료 시각이 올바르지 않습니다.')
    return segment, start, end


def _checked_info(video, end):
    with opened(video.resolve()) as capture:
        info = video_info(capture)
        first_ok, _ = capture.read()
    if not first_ok or not math.isfinite(info.fps) or min(info.fps, info.frames, info.width, info.height) <= 0:
        raise ValueError('첫 프레임 디코딩 또는 영상 메타데이터 확인 실패')
    if end > info.frames / info.fps + 1 / info.fps:
        raise ValueError('라벨 종료 시각이 영상 범위를 벗어납니다.')
    return info


def _coordinate_files(folder, video, frame_count):
    files = numbered_files(folder, video.stem)
    numbers = [number for number, _ in files]
    if not numbers or len(numbers) != len(set(numbers)):
        raise ValueError('좌표 프레임이 없거나 동일 번호가 중복됩니다.')
    if max(numbers) >= frame_count:
        raise ValueError('좌표 번호가 영상 메타데이터 프레임 범위를 벗어납니다.')
    return dict(files)


def _check_sample(path):
    """구간 안의 좌표 파일 하나만 열어 봅니다. 전체 품질 검사가 아닙니다."""
    person = one_person(read_json(path, 'utf-8-sig')['people'], '좌표 샘플의 사람 수가 한 명이 아닙니다.')
    for field, joints in FIELDS_2D.items():
        if len(person[field]) != joints * 3 or not all_numbers(person[field]):
            raise ValueError(f'좌표 샘플 구조가 예상과 다릅니다: {field}')


def inspect_row(row):
    """목록의 한 줄을 검사하고, 검사표에 더할 항목을 돌려줍니다. 문제가 있으면 오류를 냅니다."""
    video, folder, label_path = _source_paths(row)
    segment, start, end = _word_segment(label_path, video)
    info = _checked_info(video, end)
    files = _coordinate_files(folder, video, info.frames)
    selected = frames_between(start, end, info.fps, info.frames)
    if not selected:
        raise ValueError('라벨 시간 구간에 프레임이 없습니다.')
    present = [index for index in selected if index in files]
    missing = [index for index in selected if index not in files]
    if not present:
        raise ValueError('동작 구간 전체에 좌표 파일이 없습니다.')
    _check_sample(files[present[0]])
    conditions = {'missing_coordinates_in_label_interval': bool(missing),
                  'coordinate_files_fewer_than_video_frames': len(files) < info.frames}
    warnings = [name for name, found in conditions.items() if found]
    return {
        'status': 'checked_with_warning' if warnings else 'checked',
        'fps': info.fps, 'video_frames_metadata': info.frames, 'width': info.width, 'height': info.height,
        'label_start_seconds': start, 'label_end_seconds': end,
        'source_label_names': '|'.join(attribute_names(segment, str)),
        'interval_first_frame_0based': selected[0], 'interval_last_frame_0based': selected[-1],
        'interval_frames_expected': len(selected), 'interval_frames_available': len(present),
        'interval_missing_indices_0based': '|'.join(map(str, missing)),
        'warnings': '|'.join(warnings), 'error': '',
    }


def check_inputs(manifest, rows, angle, folder):
    """목록 전체를 검사하고 검사표와 요약을 저장합니다. 한 영상이 끝날 때마다 검사표를 다시 씁니다."""
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / f'input_check_{angle}_{stamp()}.csv'
    fields = list(rows[0]) + [name for name in RESULT_FIELDS if name not in rows[0]]
    result = []
    for index, row in enumerate(rows, 1):
        item = dict(row)
        try:
            item.update(inspect_row(row))
        except Exception as exc:
            item.update(status='needs_review', error=str(exc))
        result.append(item)
        print(f"[{index}/{len(rows)}] {resolve_saved_path(row['video']).stem}: {item['status']}", flush=True)
        write_rows(report_path, result, fields)
    counts = collections.Counter(row['status'] for row in result)
    write_json(report_path.with_suffix('.json'), _summary(manifest, rows, angle, counts, report_path), allow_nan=True)
    return report_path, counts


def _summary(manifest, rows, angle, counts, report_path):
    import cv2
    return {
        'manifest_sha256': sha256_file(manifest),
        'selected_angle': angle, 'sequences': len(rows), 'status_counts': dict(counts),
        'by_class': dict(collections.Counter(row['preparation_class_id'] for row in rows)),
        'opencv_version': cv2.__version__,
        'scope': 'Metadata, first video frame, label interval, keypoint filenames and one coordinate JSON per '
                 'sequence checked. Not full video decode, VFR detection, temporal alignment or landmark quality '
                 'validation.',
        'time_assumption': 'Constant frame rate; coordinate number 0 corresponds to video frame 0. '
                           'Assumption not independently verified.',
        'missing_policy': 'Keep source indices. Missing coordinates remain a warning, not an automatic rejection. '
                          'No arrays or masks generated by this check.',
        'report': str(report_path.resolve()),
    }
