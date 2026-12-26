"""화면 조작에서 학습 기록까지의 이벤트 흐름 그림입니다."""
from .canvas import BLUE, MUTED, ORANGE, PURPLE, TEAL, Diagram

PRACTICE = (
    ('본보기 · 따라 하기', ('lesson_started', '학습 단위 시작')),
    ('준비 · 시도 시작', ('practice_attempt', '3 · 2 · 1 후 동작 입력')),
    ('동작 판정', ('recognition_result', '성공·미인식 결과 기록')),
)
NEXT_ACTIONS = (
    (62, '실패 후 다시 시작', ('retry + practice_attempt', '이전 실패와 새 시도 연결', '동작 판정 단계로 재진입'), ORANGE),
    (471, '한 번 더', ('practice_attempt', '새 연습 시도 기록', '준비 단계부터 반복'), BLUE),
    (880, '누적 세 번째 성공', ('lesson_completed', '학습 완료 기록', '닫기·마치기: lesson_ended'), PURPLE),
)


def draw():
    diagram = Diagram(1040, 'APP EXPERIENCE · LEARNING EVENTS', '화면 조작에서 학습 기록까지',
                      '시작·시도·판정·재시도를 구분한 이벤트 흐름')
    diagram.section(154, 266, 190, '01  PRACTICE  ·  본보기에서 동작 판정까지', TEAL, '#eaf7f3')
    diagram.cards(220, 150, PRACTICE, TEAL)
    diagram.arrows(295)
    diagram.section(458, 278, 495, '02  NEXT ACTION  ·  결과 이후의 사용자 선택', BLUE, '#edf3fc')
    for x, title, lines, color in NEXT_ACTIONS:
        diagram.card(x, 525, 170, title, lines, color)
    diagram.line(1049, 380, 1049, 443)
    diagram.text(1025, 412, '결과에 따른 분기', 17, MUTED, anchor='end')
    _draw_feedback(diagram)
    return diagram.finish('retry와 practice_attempt는 서로 다른 이벤트 유형 · 두 기록을 연습 두 번으로 중복 집계하지 않음')


def _draw_feedback(diagram):
    diagram.section(778, 180, 818, '03  USER FEEDBACK  ·  번역 후보의 확인과 수정', PURPLE, '#f2edfa')
    diagram.text(64, 861, 'answer_selected', 24, PURPLE, 700)
    diagram.text(64, 899, 'was_corrected = false  기존 후보 확인', 19, MUTED)
    diagram.text(650, 899, 'was_corrected = true  다른 낱말로 수정', 19, MUTED)
    diagram.text(62, 937, '상세 열기·탭 이동 자체는 이벤트 미생성 · 학습 화면 닫기는 lesson_ended', 17, MUTED)
