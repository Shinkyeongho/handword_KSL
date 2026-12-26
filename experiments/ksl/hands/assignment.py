"""프레임마다 검출된 손을 왼손·오른손 자리에 배정합니다.

양손의 최근 위치를 모두 알면 두 버전 모두 손목 거리로 배정합니다.
위치를 모를 때 시작하는 방법만 다르므로, 그 부분을 SEEDING에서 골라 넣습니다.
좌표를 새로 만들거나 빈 곳을 채우지 않으며, 애매하면 배정을 보류합니다.
"""
from collections import Counter
from dataclasses import dataclass
import itertools
import math

from ..landmarks import HAND_JOINTS, SIDES


@dataclass(frozen=True)
class Limits:
    """거리의 단위는 영상 너비입니다. 분류 성능으로 검증한 값이 아닙니다."""
    max_gap: int = 5
    max_distance: float = 0.25
    min_margin: float = 0.04
    label_score_min: float = 0.7


DEFAULT_LIMITS = Limits()


def _first_categories(detections):
    return [d['categories'][0] if d['categories'] else {} for d in detections]


def seed_both_hands(detections, wrists, tracks, limits):
    """v1: 서로 다른 이름의 두 손이 함께, 충분한 점수로 보일 때만 시작합니다."""
    categories = _first_categories(detections)
    distinct = len(categories) == 2 and {c.get('name') for c in categories} == set(SIDES)
    if not distinct or not all((c.get('score') or 0) >= limits.label_score_min for c in categories):
        return [], 'await_two_distinct_labels'
    return [(index, c['name']) for index, c in enumerate(categories)], 'label_seed_candidate'


def seed_reliable_labels(detections, wrists, tracks, limits):
    """v2: 한 손만 보여도 이름이 겹치지 않고 점수가 충분하면 시작합니다."""
    categories = _first_categories(detections)
    names = Counter(c.get('name') for c in categories)
    chosen = []
    for index, category in enumerate(categories):
        side, score = category.get('name'), category.get('score')
        if side not in SIDES or names[side] != 1 or score is None or score < limits.label_score_min:
            continue
        # 같은 손의 최근 위치에서 급격히 멀어진 후보를 이름만으로 받아들이지 않습니다.
        if side in tracks and math.dist(wrists[index], tracks[side][0]) > limits.max_distance:
            continue
        chosen.append((index, side))
    return chosen, 'partial_label_candidate' if chosen else 'await_reliable_label'


SEEDING = {'v1': seed_both_hands, 'v2': seed_reliable_labels}


def match_by_position(wrists, tracks, limits):
    """양손의 최근 위치와 가장 가까운 조합을 고릅니다. 멀거나 두 조합이 비슷하면 보류합니다."""
    candidates = []
    for sides in itertools.permutations(SIDES, len(wrists)):
        distances = [math.dist(wrist, tracks[side][0]) for wrist, side in zip(wrists, sides)]
        candidates.append((sum(distances), sides, distances))
    candidates.sort(key=lambda item: item[0])
    best, second = candidates
    if max(best[2]) > limits.max_distance:
        return [], 'distance_too_large'
    if second[0] - best[0] < limits.min_margin:
        return [], 'ambiguous_position'
    return list(enumerate(best[1])), 'position_candidate'


def _wrists(detections, aspect):
    """손목 위치 목록입니다. 좌표가 하나라도 올바르지 않으면 None입니다."""
    wrists = []
    for detection in detections:
        points = detection['landmarks']
        if len(points) != HAND_JOINTS or any(
                value is None or not math.isfinite(value) for point in points for value in point[:2]):
            return None
        wrists.append((points[0][0], points[0][1] * aspect))
    return wrists if len(wrists) in (1, 2) else None


def assign(frames, aspect, version='v1', limits=DEFAULT_LIMITS):
    """프레임 목록을 순서대로 보며 배정합니다. aspect는 영상의 높이 ÷ 너비입니다."""
    seed = SEEDING[version]
    tracks = {}
    rows = []
    for frame in frames:
        number, detections = frame['frame_number'], frame['detections']
        tracks = {side: last for side, last in tracks.items() if number - last[1] <= limits.max_gap}
        row = {'frame_number': number, 'assignments': [], 'status': 'no_detections'}
        rows.append(row)
        if not detections:
            continue
        wrists = _wrists(detections, aspect)
        if wrists is None:
            row['status'] = 'invalid_detection'
            continue
        if len(tracks) == len(SIDES):
            chosen, row['status'] = match_by_position(wrists, tracks, limits)
        else:
            chosen, row['status'] = seed(detections, wrists, tracks, limits)
        for index, side in chosen:
            row['assignments'].append({'detection_index': detections[index]['detection_index'], 'side': side})
            tracks[side] = (wrists[index], number)
    return rows
