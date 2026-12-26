"""실습용 DB와 Kafka 토픽의 이름 규칙입니다. 다른 자료와 섞이지 않게 접두사를 확인합니다."""
import re

LOCAL_BROKER = '127.0.0.1:19092'
TOPIC_KINDS = ('requested', 'completed', 'failed')


def check_database(name, message='실습 DB 이름을 확인하세요.'):
    if not re.fullmatch(r'ksl_demo_[A-Za-z0-9_]{1,48}', name):
        raise ValueError(message)


def check_prefix(prefix):
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', prefix):
        raise ValueError('토픽 접두사를 확인하세요.')


def topics(prefix):
    """요청·완료·실패 이벤트의 토픽 이름입니다."""
    return {kind: f'{prefix}.{kind}.v1' for kind in TOPIC_KINDS}
