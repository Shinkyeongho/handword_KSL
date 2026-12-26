"""접수한 JSON에서 요청 키와 입력을 꺼내 검사합니다."""
from dataclasses import dataclass
import hashlib
import json
import re

from ..features.hand_local import transform
from ..features.model_input import BASE_SHAPE, XY_VALUES
from ..landmarks import HAND_JOINTS
from ..models.versions import BASE_V2, INPUT_KIND, LOCAL_VARIANT, REQUEST_VERSION
from .errors import ApiError

FULL_KEY_MESSAGE = 'client_request_id는 영문·숫자·밑줄·하이픈 1~80자입니다.'
SHORT_KEY_MESSAGE = 'client_request_id 형식을 확인하세요.'


@dataclass(frozen=True)
class JobRequest:
    """검사를 통과한 요청입니다. fingerprint가 같으면 같은 입력입니다."""
    key: str
    value: object
    fingerprint: str


def request_fingerprint(value):
    """이전에 저장한 작업과 비교할 수 있도록 처음 정한 방식 그대로 해시를 만듭니다."""
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def request_key(payload, message):
    """같은 요청을 다시 보냈는지 구분하는 키를 확인합니다."""
    key = payload.get('client_request_id')
    if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', key):
        raise ApiError(422, 'INVALID_REQUEST', message)
    return key


def validate_features(value):
    """전처리가 끝난 (30, 177) 특징인지 확인합니다. 문제가 있으면 ValueError입니다."""
    import numpy as np
    if not isinstance(value, dict) or value.get('schema_version') != REQUEST_VERSION:
        raise ValueError('특징 요청 버전이 다릅니다.')
    if not isinstance(value.get('request_id'), str) or not value['request_id'].strip():
        raise ValueError('특징 입력의 request_id가 필요합니다.')
    if value.get('preprocessing_version') != BASE_V2 or value.get('input_kind') != INPUT_KIND:
        raise ValueError('전처리 버전·입력 의미를 확인하세요. 원시 XYZ 입력은 받지 않습니다.')
    x = np.asarray(value.get('features'))
    if x.shape != BASE_SHAPE or x.dtype.kind not in 'fiu':
        raise ValueError('features는 숫자로 된 (30,177) 배열이어야 합니다.')
    with np.errstate(over='ignore', invalid='ignore'):
        x = x.astype(np.float32)
    transform(x, LOCAL_VARIANT)
    if not x[:, XY_VALUES:XY_VALUES + 2 * HAND_JOINTS].any():
        raise ValueError('사용 가능한 손 좌표가 없습니다.')


class FeatureRequestReader:
    """특징 배열을 담은 요청을 읽습니다. 다른 입력을 받으려면 validate를 바꿉니다."""

    def __init__(self, key_message=FULL_KEY_MESSAGE, validate=validate_features):
        self.key_message = key_message
        self.validate = validate

    def read(self, payload):
        if not isinstance(payload, dict):
            raise ApiError(422, 'INVALID_REQUEST', 'JSON 객체가 필요합니다.')
        key, value = request_key(payload, self.key_message), payload.get('input')
        try:
            self.validate(value)
            return JobRequest(key, value, request_fingerprint(value))
        except (ValueError, TypeError, OverflowError) as error:
            raise ApiError(422, 'INVALID_FEATURE_INPUT', str(error)) from error


def reuse(row, request):
    """같은 키로 접수한 작업을 돌려줍니다. 입력이 다르면 거부합니다."""
    if row['fingerprint'] != request.fingerprint:
        raise ApiError(409, 'IDEMPOTENCY_CONFLICT', '같은 요청 키에 다른 입력을 사용할 수 없습니다.')
    return row
