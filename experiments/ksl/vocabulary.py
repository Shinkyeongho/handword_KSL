"""실험에서 쓰는 단어, 데이터 형식 이름, 데이터 분할 규칙입니다."""

DISPLAY_NAMES = {
    'coffee': '커피', 'milk': '우유', 'cold': '춥다', 'thanks': '감사',
    'sleep_v1': '자다1', 'sleep_v2': '자다2', 'sleep_v3': '자다3', 'sleep_v4': '자다4(잠자다)',
}
CLASSES = ['coffee', 'milk', 'sleep_v1', 'sleep_v2', 'sleep_v3', 'sleep_v4', 'cold', 'thanks']
SPLITS = ('train', 'validation', 'test')


def display_name(class_id):
    """화면에 보여 줄 한글 이름입니다. 모르는 분류는 번호를 그대로 씁니다."""
    return DISPLAY_NAMES.get(class_id, class_id)


def split_for(code):
    """촬영 코드 번호로 학습·검증·시험을 나눕니다. 같은 촬영 코드는 한쪽에만 들어갑니다."""
    code = int(code)
    if 1 <= code <= 10:
        return 'train'
    if 11 <= code <= 12:
        return 'validation'
    if 13 <= code <= 16:
        return 'test'
    raise ValueError('예상 범위 밖 촬영 코드입니다.')
