"""카메라 프레임마다 손을 검출하고, 좌우가 분명한 손만 기록용 모양으로 바꿉니다."""
from contextlib import contextmanager
import math
import time

from ..landmarks import HAND_JOINTS, SIDES
from ..review.drawing import draw_live_hand
from ..vision.detectors import hand_detector, to_mediapipe
from ..vision.video import opened

CAMERA_CLOSED = '웹캠을 열지 못했습니다. 다른 카메라 창을 종료하세요.'
READY_COLOR = (0, 255, 0)


def empty_hand():
    return {'present': False, 'landmarks': None}


def coordinates(landmarks):
    return [[float(p.x), float(p.y), float(p.z)] for p in landmarks]


def outside_image(points):
    """화면 범위(0~1)를 벗어난 관절 수입니다."""
    return sum(not (0 <= x <= 1 and 0 <= y <= 1) for x, y, z in points)


def hand_record(category, points):
    return {'present': True, 'handedness_score': float(category.score), 'landmarks': points}


def pack_hands(result):
    """검출 결과를 왼손·오른손 자리에 넣고, 넣지 못한 이유를 함께 돌려줍니다."""
    hands = {side: empty_hand() for side in SIDES}
    if len(result.hand_landmarks) != len(result.handedness):
        return hands, ['result_length_mismatch']
    issues, seen = [], set()
    for landmarks, categories in zip(result.hand_landmarks, result.handedness):
        if not categories or len(landmarks) != HAND_JOINTS:
            issues.append('incomplete_hand')
            continue
        side = categories[0].category_name
        if side not in hands:
            issues.append('unknown_handedness')
        elif side in seen:
            # 같은 이름이 두 번 나오면 어느 쪽인지 알 수 없어 둘 다 쓰지 않습니다.
            hands[side] = empty_hand()
            issues.append(f'ambiguous_{side}')
        else:
            seen.add(side)
            points = coordinates(landmarks)
            if all(math.isfinite(value) for point in points for value in point):
                hands[side] = hand_record(categories[0], points)
            else:
                issues.append(f'nonfinite_{side}')
    return hands, issues


@contextmanager
def webcam(*closed_messages, index=0):
    """카메라를 엽니다. 열지 못하면 안내한 뒤 None을 넘깁니다."""
    import cv2
    try:
        with opened(index, check=False) as camera:
            if not camera.isOpened():
                for message in closed_messages or (CAMERA_CLOSED,):
                    print(message)
            yield camera if camera.isOpened() else None
    finally:
        cv2.destroyAllWindows()


class LiveHandDetector:
    """실제 시간을 항상 증가하는 밀리초로 바꿔 검출기에 넘깁니다."""

    def __init__(self, detector, origin):
        self.detector = detector
        self.origin = origin
        self.timestamp = -1

    def detect(self, frame, now):
        self.timestamp = max(int((now - self.origin) * 1000), self.timestamp + 1)
        return self.detector.detect_for_video(to_mediapipe(frame), self.timestamp)


@contextmanager
def live_detector(model_bytes):
    origin = time.perf_counter()
    with hand_detector(model_bytes) as detector:
        yield LiveHandDetector(detector, origin)


def draw_joints(frame, points):
    """0~1 좌표를 화면 크기로 바꿔 초록 선과 빨간 점으로 그립니다."""
    height, width = frame.shape[:2]
    draw_live_hand(frame, [(int(x * width), int(y * height)) for x, y in points])


def draw_detected(frame, result):
    """좌우 구분과 상관없이 검출된 손을 모두 그립니다."""
    for landmarks in result.hand_landmarks:
        draw_joints(frame, [(p.x, p.y) for p in landmarks])


def pressed_key():
    import cv2
    return cv2.waitKey(1) & 0xFF
