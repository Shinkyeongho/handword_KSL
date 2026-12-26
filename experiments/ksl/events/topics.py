"""검사용 토픽을 만들고, 이벤트를 발행하고, 브로커 주소로 접속되는지 확인합니다."""
from contextlib import closing
import json
import socket

ATTEMPT_TOPIC = 'ksl.demo.learning-attempt.mongodb-test.v1'
TEAM_TOPIC = 'ksl.demo.team-contract-test.v1'
STREAM_TOPIC = 'ksl.demo.learning-attempt.synthetic.v1'
RETENTION_MS = '86400000'


def _admin(broker):
    from kafka import KafkaAdminClient
    return closing(KafkaAdminClient(bootstrap_servers=broker, request_timeout_ms=10000))


def prepare_topic(broker, topic=ATTEMPT_TOPIC):
    """토픽이 없으면 만듭니다."""
    from kafka.admin import NewTopic
    from kafka.errors import TopicAlreadyExistsError
    with _admin(broker) as admin:
        try:
            admin.create_topics([NewTopic(topic, 1, 1, topic_configs={'retention.ms': RETENTION_MS})])
        except TopicAlreadyExistsError:
            pass


def topic_exists(broker, topic):
    with _admin(broker) as admin:
        return topic in admin.list_topics()


def producer_client(broker):
    from kafka import KafkaProducer
    return closing(KafkaProducer(bootstrap_servers=broker, acks='all',
                                 value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode('utf-8')))


def publish(producer, topic, event, key='event_id'):
    """이벤트를 보내고 Kafka가 저장한 위치를 돌려줍니다."""
    return producer.send(topic, key=event[key].encode(), value=event).get(timeout=10)


def check_broker(broker):
    """Kafka가 알려 준 주소로 실제 접속되는지 확인합니다."""
    with _admin(broker) as admin:
        metadata = admin.describe_cluster()
        exists = ATTEMPT_TOPIC in admin.list_topics()
    if not metadata['brokers']:
        raise RuntimeError('Kafka가 브로커 주소를 반환하지 않았습니다.')
    for advertised in metadata['brokers']:
        host, port = advertised['host'], advertised['port']
        with socket.create_connection((host, port), timeout=5):
            print(f'[PASS] Kafka가 알려 준 주소로 TCP 접속: {host}:{port}', flush=True)
    print(f"Kafka 클러스터 ID: {metadata.get('cluster_id') or '(미제공)'}", flush=True)
    print(f"시험 토픽 {ATTEMPT_TOPIC}: {'존재' if exists else '미생성 또는 조회 권한 없음'}", flush=True)
