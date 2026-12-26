"""원시 손 검출 하나에 배정 규칙을 적용해, 결과를 학습과 분리된 실험 기록으로 저장합니다."""
from dataclasses import asdict

from ..common.files import read_json, sha256_file, to_json, write_json
from ..common.folders import KSL_DATA, latest, resolve_saved_path, stamp
from ..vision.raw_hands import SCHEMA as RAW_HANDS_SCHEMA
from ..vision.video import opened
from .assignment import DEFAULT_LIMITS, assign

PILOT_FOLDER = KSL_DATA / 'hand_tracking_pilot'
V2_FOLDER = KSL_DATA / 'hand_assignment_v2_experiment'
V2_SCHEMA = 'hand-assignment-v2-shadow-experiment-v1'
WEBCAM_SCHEMA = 'webcam-short-clip-v1'
SETTING_NAMES = {'max_gap': 'max_gap_frames', 'max_distance': 'max_distance_image_width_units',
                 'min_margin': 'min_cost_margin_image_width_units', 'label_score_min': 'label_seed_score_min'}


def assignment_settings():
    """배정에 쓴 기준을 기록용 이름으로 바꿉니다."""
    return {SETTING_NAMES[name]: value for name, value in asdict(DEFAULT_LIMITS).items()}


def _aspect(video):
    """영상의 높이 ÷ 너비입니다."""
    import cv2
    with opened(video, '영상 열기 실패') as capture:
        width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not (width > 0 and height > 0):
            raise ValueError('영상 크기 확인 실패')
    return height / width


def run_pilot(raw_path):
    """v1 규칙의 배정 결과를 저장하고 (원시 검출, 배정, 저장 경로)를 돌려줍니다."""
    saved = read_json(raw_path)
    if saved.get('schema_version') != RAW_HANDS_SCHEMA:
        raise ValueError('진단 파일 형식을 확인하세요.')
    rows = assign(saved['frames'], _aspect(resolve_saved_path(saved['source_video'])), 'v1')
    PILOT_FOLDER.mkdir(parents=True, exist_ok=True)
    path = PILOT_FOLDER / f'{raw_path.stem}_{stamp()}.json'
    write_json(path, {
        'source_raw': str(raw_path.resolve()), 'settings': {**assignment_settings(), 'validated': False},
        'note': 'Experimental assignment candidates only. Missing detections are not filled. No training or source '
                'overwrite. Anatomical labels depend on model seed correctness.',
        'frames': rows}, allow_nan=True)
    return saved, rows, path


def latest_raw_hands():
    paths = (KSL_DATA / 'new_video_predictions').glob('*/raw_hands.json')
    return latest(paths, '저장된 손 검출 결과가 없습니다.').resolve()


def _webcam_aspect(video):
    """촬영 기록 JSON에 적힌 크기를 씁니다."""
    capture = read_json(video.with_suffix('.json'))
    if capture.get('schema_version') != WEBCAM_SCHEMA \
            or resolve_saved_path(capture['video']).resolve() != video.resolve():
        raise ValueError('이 실험은 촬영 기록 JSON이 있는 웹캠 영상에 사용하세요.')
    width, height = capture['width'], capture['height']
    if min(width, height) <= 0:
        raise ValueError('영상 크기가 올바르지 않습니다.')
    return height / width


def _selected_frames(folder, video_hash):
    """같은 폴더의 최신 모델 비교가 고른 프레임 번호입니다. 비교 기록이 없으면 None입니다."""
    paths = list(folder.glob('feature_comparison_*.json'))
    if not paths:
        return None
    comparison = read_json(latest(paths))
    if comparison['video_sha256'] != video_hash:
        raise ValueError('비교 결과와 영상이 다릅니다.')
    return set(comparison['selected_source_frames_1based'])


def summarize(frames, rows, selected=None):
    """검출한 손과 배정한 손의 수, 보류가 남은 프레임을 셉니다."""
    pairs = [(frame, row) for frame, row in zip(frames, rows)
             if selected is None or frame['frame_number'] in selected]
    return {'frames': len(pairs), 'raw_detections': sum(len(frame['detections']) for frame, _ in pairs),
            'assigned_detections': sum(len(row['assignments']) for _, row in pairs),
            'frames_with_unassigned_detection': [frame['frame_number'] for frame, row in pairs
                                                 if len(row['assignments']) < len(frame['detections'])]}


def compare_versions(raw_path, output):
    """v1과 v2 배정을 같은 검출에 적용해 비교하고 (원시 검출, v2 배정)을 돌려줍니다."""
    raw = read_json(raw_path)
    if raw.get('schema_version') != RAW_HANDS_SCHEMA:
        raise ValueError('원시 검출 형식을 확인하세요.')
    video = resolve_saved_path(raw['source_video'])
    if sha256_file(video) != raw['video_sha256']:
        raise ValueError('원본 영상이 변경됐습니다.')
    aspect = _webcam_aspect(video)
    before, after = (assign(raw['frames'], aspect, version) for version in ('v1', 'v2'))
    selected = _selected_frames(raw_path.parent, raw['video_sha256'])
    summary = {'scope': '최신 비교의 선택 프레임' if selected is not None else '원본 전체 프레임',
               'before': summarize(raw['frames'], before, selected),
               'experiment': summarize(raw['frames'], after, selected)}
    limits = asdict(DEFAULT_LIMITS)
    report = {
        'schema_version': V2_SCHEMA, 'source_raw': str(raw_path), 'source_raw_sha256': sha256_file(raw_path),
        'video_sha256': raw['video_sha256'], 'settings': {'max_gap_frames': limits.pop('max_gap'), **limits},
        'summary': summary, 'frames': after,
        'limitations': ['좌표를 새로 검출하거나 미검출을 보간하지 않음. 기존 분류 모델과 전처리를 변경하지 않음.',
                        '라벨 점수는 해부학적 좌우의 정확성 보장이 아님. 단일 라벨 초기화로 오배정 위험이 증가할 수 있음.',
                        '배정 수 증가는 좌표 정확도나 분류 성능 향상 입증이 아님.'],
        'classification_evaluated': False}
    output.mkdir(parents=True, exist_ok=True)
    target = output / f'{video.stem}_{stamp()}.json'
    write_json(target, report)
    print('비교 범위:', summary['scope'])
    print(to_json(summary))
    print('저장:', target.resolve())
    return raw, after
