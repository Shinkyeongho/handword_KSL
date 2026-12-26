"""촬영 코드 그룹이 학습·검증·시험에 겹치지 않는지, 분할마다 모든 분류가 있는지 확인합니다."""
from ..vocabulary import SPLITS


def groups_of(split, groups):
    """분할 이름마다 촬영 코드 그룹의 집합을 만듭니다."""
    return {name: set(groups[split == name].tolist()) for name in SPLITS}


def overlapping(sets):
    """둘 이상의 분할에 함께 있는 그룹이 하나라도 있으면 참입니다."""
    return sum(map(len, sets.values())) != len(set().union(*sets.values()))


def splits_without_all_classes(split, labels, class_count):
    """모든 분류가 있지 않은 분할의 이름입니다."""
    wanted = set(range(class_count))
    return [name for name in SPLITS if set(labels[split == name].tolist()) != wanted]
