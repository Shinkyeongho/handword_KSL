"""카메라와 손 검출이 되는지 화면으로 확인합니다. 저장하는 것은 없습니다."""
import time

from ..common.folders import HAND_MODEL
from ..review.drawing import write_text
from .live_hands import READY_COLOR, draw_detected, live_detector, pressed_key, webcam

PRINT_SECONDS = 1.0


def _show_camera(camera):
    import cv2
    print('웹캠 실행 성공')
    print('종료: 카메라 창을 선택한 상태에서 Q 키를 누르세요.')
    while True:
        success, frame = camera.read()
        if not success:
            print('카메라에서 화면을 읽지 못했습니다.')
            return
        cv2.imshow('Camera Test - Press Q to quit', frame)
        if pressed_key() == ord('q'):
            return


def check_camera():
    """카메라 화면만 보여 줍니다."""
    try:
        with webcam('웹캠을 열지 못했습니다.', '카메라 권한과 다른 프로그램의 카메라 사용 여부를 확인하세요.') as camera:
            if camera:
                _show_camera(camera)
    finally:
        print('카메라를 종료했습니다.')


def _print_wrists(result):
    if not result.hand_landmarks:
        print('손 미검출')
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        wrist = landmarks[0]
        print(f'{handedness[0].category_name} 손목: x={wrist.x:.3f}, y={wrist.y:.3f}, z={wrist.z:.3f}')


def _show_hands(camera, live):
    import cv2
    print('손을 카메라에 보여 주세요.')
    print('카메라 창에서 영문 q를 누르면 종료합니다.')
    last_print = live.origin
    while True:
        success, frame = camera.read()
        if not success:
            print('카메라 화면을 읽지 못했습니다.')
            return
        now = time.perf_counter()
        result = live.detect(frame, now)
        draw_detected(frame, result)
        if now - last_print >= PRINT_SECONDS:
            _print_wrists(result)
            last_print = now
        write_text(frame, f'Hands: {len(result.hand_landmarks)} | Q: quit', (10, 30), 0.7, READY_COLOR, 2)
        cv2.imshow('Hand Landmarker Test', frame)
        if pressed_key() == ord('q'):
            return


def check_hands():
    """검출한 손을 그리고, 1초마다 손목 좌표를 출력합니다."""
    if not HAND_MODEL.is_file():
        print(f'모델 파일이 없습니다: {HAND_MODEL}')
        return
    model_bytes = HAND_MODEL.read_bytes()
    with webcam('웹캠을 열지 못했습니다.') as camera:
        if camera:
            with live_detector(model_bytes) as live:
                _show_hands(camera, live)
