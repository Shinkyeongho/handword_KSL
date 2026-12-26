"""모델을 만들 때의 코드와 지금 코드가 같은 계산을 하는지 해시로 확인합니다.

모델에는 손 배정과 특징 변환 파일의 SHA-256이 들어 있습니다. 파일 위치나 표현만 바뀌고
계산 결과가 같다고 확인한 해시들은 한 묶음으로 적어, 이전에 만든 모델도 그대로 쓸 수 있게 합니다.
"""
from pathlib import Path

from ..common.files import sha256_file

PACKAGE = Path(__file__).resolve().parents[1]
TRANSFORM_FILE = PACKAGE / 'features/hand_local.py'
ASSIGNMENT_FILE = PACKAGE / 'hands/assignment.py'

EQUIVALENT_CODE = (
    # 손 모양·위치 분리 변환: 정리하기 전 hand_local_features.py, 현재 features/hand_local.py
    frozenset({'cbebe9fa1698cb92d4622233b0b323946cd82eef4d0cdfc651e612e4fb2d2444',
               'f7da22b65b99cc26dc5d7f61bc1e58fab4e779a12a72d1803ad0401ca0b3ede4'}),
    # 손 배정 v2: 정리하기 전 track_hands_v2_experiment.py 두 벌, 현재 hands/assignment.py
    frozenset({'985dfd28f73a29de243bd9a4ae993c42520e27b7f9891f608c91364e219b06d6',
               'd7f76abea406975828e9ac50459f755ec650789787906aa644a407507f14e45a',
               'b8c09b58afc0eb76aa9520f3f23dcd0c99294608cdffeacbaf4ec6ed361aa3b7'}),
)


def code_files(*patterns):
    """패키지에서 이름 규칙에 맞는 코드 파일을 {상대 경로: 경로}로 모읍니다."""
    files = {path for pattern in patterns for path in PACKAGE.glob(pattern)}
    return {path.relative_to(PACKAGE).as_posix(): path for path in sorted(files)}


def same_code(expected, actual):
    """두 해시가 같거나, 같은 계산으로 확인한 묶음에 함께 있으면 참입니다."""
    return expected == actual or any({expected, actual} <= group for group in EQUIVALENT_CODE)


def matches_transform(expected):
    return same_code(expected, sha256_file(TRANSFORM_FILE))


def matches_assignment(expected):
    return same_code(expected, sha256_file(ASSIGNMENT_FILE))
