"""단말 판정에서 서버 접수와 저장까지의 흐름 그림입니다."""
from .canvas import BLUE, PURPLE, TEAL, Diagram

ON_DEVICE = (
    ('카메라 · MediaPipe', ('59점 × XYZ 좌표', '영상은 단말 내부 처리')),
    ('구간 선택 · 전처리', ('동작 0.5~3초', '모델 입력 30 × 177')),
    ('r0006 GRU · 결과 UI', ('Core ML / JavaScript', '판정 후 이벤트 생성')),
)
ACCEPTANCE = (
    ('SyncCenter · Outbox', ('event_id 유지 · 파일 큐', '1.5초 배치 · 최대 100건')),
    ('Caddy · FastAPI', ('HTTPS POST /v1/events', '인증 · 이벤트 입력 검증')),
    ('Kafka 발행 확인', ('학습 이벤트 발행', '확인 후 HTTP 202 응답')),
)
PERSISTENCE = (
    ('Spark Streaming', ('체크포인트 · 시간 창 집계',)),
    ('PrivateLink · TLS', ('계정 간 사설 DB 연결',)),
    ('MongoDB 원장·집계', ('event_id 기반 이벤트 추적',)),
)


def draw():
    diagram = Diagram(1060, 'APP TELEMETRY · ASYNCHRONOUS DELIVERY', '단말 판정과 서버 접수의 경계',
                      'HTTP 202 접수와 MongoDB 저장 완료를 구분한 비동기 파이프라인')
    diagram.section(154, 245, 191, '01  ON DEVICE  ·  영상 처리와 판정', TEAL, '#eaf7f3')
    diagram.cards(220, 145, ON_DEVICE, TEAL)
    diagram.arrows(292)
    diagram.section(438, 245, 475, '02  ACCEPTANCE  ·  이벤트 보관과 서버 접수', BLUE, '#edf3fc')
    diagram.cards(504, 145, ACCEPTANCE, BLUE)
    diagram.arrows(576)
    diagram.path('M1049 660 V712 H231 V660', dashed=True)
    diagram.text(640, 739, '점선: 앱으로 돌아오는 접수 응답 · DB 저장 완료 응답과 구분', 18, BLUE, anchor='middle')
    diagram.section(778, 210, 815, '03  PERSISTENCE  ·  접수 이후 비동기 소비·저장', PURPLE, '#f2edfa')
    diagram.cards(842, 111, PERSISTENCE, PURPLE)
    diagram.arrows(899)
    diagram.path('M1225 579 H1233 V760 H50 V899 H53')
    return diagram.finish('생성 → HTTP 202: 1.53~1.59초 / 제공된 iPhone 이벤트 8건 · Kafka → DB 저장 지연은 별도 측정 필요')
