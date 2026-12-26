"""좌우를 정하지 않은 원시 손 검출 결과를 영상 전체에서 뽑아 저장합니다."""
from collections import Counter
import math

from ..common.files import create_json, read_json, sha256_file
from .detectors import hand_detector, to_mediapipe
from .video import frame_time_ms, opened, read_frames, usable_fps, video_info

SCHEMA = 'raw-hand-review-v1'
PROGRESS_FRAMES = 30


def finite_or_null(value):
    value = float(value)
    return value if math.isfinite(value) else None


def pack_result(result, index, timestamp):
    """한 프레임의 검출 결과를 JSON으로 저장할 수 있는 모양으로 바꿉니다."""
    detections = []
    for number, landmarks in enumerate(result.hand_landmarks):
        categories = result.handedness[number] if number < len(result.handedness) else []
        detections.append({
            'detection_index': number,
            'categories': [{'name': c.category_name, 'score': finite_or_null(c.score)} for c in categories],
            'landmarks': [[finite_or_null(p.x), finite_or_null(p.y), finite_or_null(p.z)] for p in landmarks],
        })
    names = Counter(d['categories'][0]['name'] for d in detections if d['categories'])
    return {'frame_number': index + 1, 'timestamp_ms': timestamp, 'detections': detections,
            'duplicate_labels': [name for name, count in names.items() if count > 1]}


def _saved_result(output, identity):
    saved = read_json(output)
    if saved.get('schema_version') != SCHEMA or any(saved.get(key) != value for key, value in identity.items()):
        raise ValueError(f'기존 진단 결과와 원본/모델이 다릅니다: {output}')
    if not saved.get('frames') or len(saved['frames']) != saved['summary']['frame_count']:
        raise ValueError('기존 진단 파일의 프레임 수가 올바르지 않습니다.')
    print(f'기존 원시 진단 결과 재사용: {output}')
    return saved


def _detect_all(capture, model, fps):
    frames = []
    with hand_detector(model.read_bytes()) as detector:
        for image in read_frames(capture):
            index = len(frames)
            timestamp = frame_time_ms(index, fps)
            frames.append(pack_result(detector.detect_for_video(to_mediapipe(image), timestamp), index, timestamp))
            if len(frames) % PROGRESS_FRAMES == 0:
                print(f'원시 검출 처리: {len(frames)}프레임', flush=True)
    return frames


def _summary(frames):
    return {'frame_count': len(frames),
            'raw_zero_detection_frames': sum(not f['detections'] for f in frames),
            'raw_two_detection_frames': sum(len(f['detections']) == 2 for f in frames),
            'duplicate_label_frames': sum(bool(f['duplicate_labels']) for f in frames)}


def extract(video, model, output):
    """손 검출 결과를 output에 저장합니다. 같은 영상·모델의 결과가 있으면 다시 씁니다."""
    import cv2
    import mediapipe as mp
    identity = {'video_sha256': sha256_file(video), 'hand_model_sha256': sha256_file(model)}
    if output.exists():
        return _saved_result(output, identity)
    with opened(video, f'영상을 열 수 없습니다: {video}') as capture:
        info = video_info(capture)
        if not usable_fps(info.fps):
            raise ValueError('영상 FPS를 확인하세요.')
        frames = _detect_all(capture, model, info.fps)
        if not frames or (info.frames > 0 and len(frames) != info.frames):
            raise RuntimeError(f'영상 읽기 상태 확인 필요: 읽은 프레임 {len(frames)}, 메타데이터 {info.frames}. 저장하지 않습니다.')
        saved = {
            'schema_version': SCHEMA, 'source_video': str(video), **identity,
            'fps': info.fps, 'timestamp_basis': 'frame_index / metadata fps; assumes constant frame rate',
            'mirrored_by_script': False, 'mediapipe_version': mp.__version__, 'opencv_version': cv2.__version__,
            'note': 'Detection indices are per-frame positions, NOT persistent identities or anatomical left/right.',
            'summary': _summary(frames), 'frames': frames,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        create_json(output, saved, '저장 후 다시 읽기 검증 실패')
        return saved
