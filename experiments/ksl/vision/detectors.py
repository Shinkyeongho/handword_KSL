"""MediaPipe 손·상체 검출기를 만들고 OpenCV 프레임을 넘겨 줍니다."""


def _options(kind, model_bytes, **limits):
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    return getattr(vision, f'{kind}LandmarkerOptions')(
        base_options=python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO, **limits)


def hand_detector(model_bytes):
    """손을 최대 두 개 찾는 검출기입니다. with 문으로 사용합니다."""
    from mediapipe.tasks.python import vision
    return vision.HandLandmarker.create_from_options(_options('Hand', model_bytes, num_hands=2))


def pose_detector(model_bytes):
    """상체 관절을 찾는 검출기입니다. with 문으로 사용합니다."""
    from mediapipe.tasks.python import vision
    return vision.PoseLandmarker.create_from_options(_options('Pose', model_bytes, num_poses=1))


def to_mediapipe(frame):
    """OpenCV의 BGR 프레임을 MediaPipe 이미지로 바꿉니다."""
    import cv2
    import mediapipe as mp
    import numpy as np
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))


def library_versions():
    """결과 파일에 남기는 라이브러리 버전입니다."""
    import cv2
    import mediapipe as mp
    import numpy as np
    return {'opencv': cv2.__version__, 'mediapipe': mp.__version__, 'numpy': np.__version__}
