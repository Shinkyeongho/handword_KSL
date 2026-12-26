"""모델과 요청에 적는 전처리 버전 이름입니다. 저장한 모델과 앱·서버 요청이 이 문자열을 비교합니다."""

BASE_V1 = 'mediapipe-xy59-mask59-nearest30-v1'
BASE_V2 = 'mediapipe-xy59-mask59-nearest30-assignment-v2-v1'
BASE_VERSIONS = {'v1': BASE_V1, 'v2': BASE_V2}

LOCAL_VARIANT = 'local_hands_keep_pose_add_wrists'
LOCAL_VALUES = 183

REQUEST_VERSION = 'sign-feature-request-experiment-v1'
RESPONSE_VERSION = 'sign-feature-response-experiment-v1'
INPUT_KIND = 'normalized_xy118_mask59'


def experiment_version(variant):
    return f'hand-local-experiment-{variant}-v1'
