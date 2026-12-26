"""손 좌표 한 장을 저장합니다. 사진은 저장하지 않으며, 수어 학습용 연속 좌표가 아닙니다."""
from datetime import datetime, timezone
import time
from uuid import uuid4

from ..common.files import write_json
from ..common.folders import DATA, HAND_MODEL
from ..landmarks import HAND_JOINTS, SIDES
from ..review.drawing import write_text
from .live_hands import (READY_COLOR, coordinates, draw_detected, empty_hand, hand_record, live_detector, outside_image,
                         pressed_key, webcam)

FOLDER = DATA / 'samples'


def _read_hands(result):
    """검출한 손을 좌우 자리에 넣습니다. 하나라도 분명하지 않으면 안내한 뒤 None을 돌려줍니다."""
    if not result.hand_landmarks:
        print('저장하지 않았습니다: 손이 검출되지 않았습니다.')
        return None
    hands = {side: empty_hand() for side in SIDES}
    for landmarks, categories in zip(result.hand_landmarks, result.handedness):
        if not categories or len(landmarks) != HAND_JOINTS:
            print('저장하지 않았습니다: 관절 또는 좌우 손 정보가 불완전합니다.')
            return None
        side = categories[0].category_name
        if side not in hands or hands[side]['present']:
            print('저장하지 않았습니다: 좌우 손 구분이 불명확합니다. 다시 시도하세요.')
            return None
        hands[side] = hand_record(categories[0], coordinates(landmarks))
    return hands


def save_snapshot(result, width, height, timestamp_ms):
    """저장했으면 파일 경로를, 저장하지 않았으면 None을 돌려줍니다."""
    import mediapipe as mp
    hands = _read_hands(result)
    if hands is None:
        return None
    present = [hand for hand in hands.values() if hand['present']]
    outside = sum(outside_image(hand['landmarks']) for hand in present)
    sample_id = str(uuid4())
    payload = {
        'schema_version': 'hand-snapshot-1', 'sample_id': sample_id,
        'saved_at_utc': datetime.now(timezone.utc).isoformat(), 'frame_timestamp_ms': timestamp_ms,
        'image': {'width': width, 'height': height, 'mirrored_by_script': False},
        'coordinate_space': 'mediapipe_image_landmarks', 'coordinate_order': ['x', 'y', 'z'],
        'hand_count': len(present), 'hands': hands, 'quality': {'xy_outside_image_count': outside},
        'mediapipe_version': mp.__version__}
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / f'hand_{sample_id}.json'
    write_json(path, payload)
    print(f'저장 완료: {path}')
    print(f'검출 손: {len(present)}개 / 화면 범위 밖 관절: {outside}개')
    return path


def _collect(camera, live):
    import cv2
    print('카메라 창을 선택하고 영문 S: 좌표 1장 저장 / Q: 종료')
    print('사진과 영상은 저장하지 않습니다. 이번 파일은 수어 학습용 시퀀스가 아닙니다.')
    saved = 0
    while True:
        success, frame = camera.read()
        if not success:
            print('카메라 화면을 읽지 못했습니다.')
            return
        result = live.detect(frame, time.perf_counter())
        height, width = frame.shape[:2]
        draw_detected(frame, result)
        write_text(frame, f'Hands: {len(result.hand_landmarks)} | S: save | Q: quit | Saved: {saved}', (10, 30), 0.55,
                   READY_COLOR, 2)
        cv2.imshow('Save Hand Coordinates', frame)
        key = pressed_key()
        if key in (ord('s'), ord('S')):
            saved += save_snapshot(result, width, height, live.timestamp) is not None
        elif key in (ord('q'), ord('Q')):
            return


def collect_snapshots():
    """S를 누를 때마다 지금 보이는 손을 저장합니다."""
    if not HAND_MODEL.is_file():
        print(f'모델 파일이 없습니다: {HAND_MODEL}')
        return
    model_bytes = HAND_MODEL.read_bytes()
    with webcam() as camera:
        if camera:
            with live_detector(model_bytes) as live:
                _collect(camera, live)
