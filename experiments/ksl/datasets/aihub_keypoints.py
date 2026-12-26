"""AI Hub 수어 데이터의 라벨과 관절 좌표 파일을 읽습니다."""
import math
from pathlib import Path
import re

from ..common.files import read_json

# 관절 묶음과 관절 수입니다. 얼굴은 사용하지 않습니다.
GROUPS = {'hand_left': 21, 'hand_right': 21, 'pose': 25}
JOINTS = sum(GROUPS.values())
FIELDS_2D = {f'{group}_keypoints_2d': joints for group, joints in GROUPS.items()}
JOINT_ORDER = 'Left hand 0..20, Right hand 0..20, Pose 0..24'


def one_person(people, message):
    """사람이 한 명인 프레임만 받아들입니다."""
    if not isinstance(people, list):
        return people
    if len(people) != 1:
        raise ValueError(message)
    return people[0]


def all_numbers(values):
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def label_segment(label, video, name_error, count_error):
    """라벨이 이 영상의 것인지, 단어 구간이 하나뿐인지 확인하고 그 구간을 돌려줍니다."""
    if Path(label['metaData']['name']).name != video.name:
        raise ValueError(name_error)
    segments = label.get('data', [])
    if len(segments) != 1:
        raise ValueError(count_error.format(count=len(segments)))
    return segments[0]


def attribute_names(segment, convert=lambda name: name):
    return [convert(attribute.get('name', '')) for attribute in segment.get('attributes', [])]


def numbered_files(folder, stem):
    """`영상이름_번호_keypoints.json` 파일을 (번호, 경로)로 찾습니다."""
    pattern = re.compile(re.escape(stem) + r'_(\d+)_keypoints\.json$')
    matches = ((pattern.fullmatch(path.name), path) for path in folder.iterdir())
    return [(int(match.group(1)), path) for match, path in matches if match and path.is_file()]


def load_frames(folder, stem):
    """0번부터 빠짐없이 이어지는 좌표 파일을 순서대로 읽습니다."""
    found = sorted(numbered_files(folder, stem), key=lambda item: item[0])
    if not found or [number for number, _ in found] != list(range(len(found))):
        raise ValueError('좌표 파일 번호가 0부터 연속인지, 영상 이름과 일치하는지 확인하세요.')
    frames = []
    for _, path in found:
        person = one_person(read_json(path, 'utf-8-sig')['people'], f'사람 수를 확인해야 합니다: {path.name}')
        for field, joints in FIELDS_2D.items():
            if len(person[field]) != joints * 3 or not all_numbers(person[field]):
                raise ValueError(f'2D 좌표 형식이 올바르지 않습니다: {path.name} / {field}')
        frames.append(person)
    return frames


def frames_between(start, end, fps, count):
    """시작 시각 이상, 끝 시각 미만인 프레임 번호입니다. 일정한 프레임 속도를 전제로 합니다."""
    return [index for index in range(count) if start <= index / fps < end]


def person_arrays(person, message, finite_3d=False):
    """한 사람의 좌표를 관절 67개 순서의 배열 네 개로 나눕니다. message의 {group}에는 묶음 이름이 들어갑니다."""
    import numpy as np
    flat, spatial = [], []
    for group, joints in GROUPS.items():
        two = np.asarray(person[f'{group}_keypoints_2d'], dtype=np.float32)
        three = np.asarray(person[f'{group}_keypoints_3d'], dtype=np.float32)
        if two.shape != (joints * 3,) or three.shape != (joints * 4,) or finite_3d and not np.isfinite(three).all():
            raise ValueError(message.format(group=group))
        flat.append(two.reshape(joints, 3))
        spatial.append(three.reshape(joints, 4))
    two, three = np.concatenate(flat), np.concatenate(spatial)
    return {'xy': two[:, :2], 'confidence_2d': two[:, 2], 'xyz': three[:, :3], 'auxiliary_3d': three[:, 3]}
