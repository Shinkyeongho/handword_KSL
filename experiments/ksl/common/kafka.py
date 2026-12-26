"""Kafka에 이벤트를 보내고, 정해진 위치의 이벤트를 다시 읽습니다."""
from contextlib import contextmanager
import json
import time

SEND_TIMEOUT_SECONDS = 15


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')


def make_producer(broker, **options):
    """브로커가 저장을 확인한 뒤에야 성공으로 봅니다(acks='all')."""
    from kafka import KafkaProducer
    return KafkaProducer(bootstrap_servers=broker, acks='all', value_serializer=encode, **options)


@contextmanager
def opened_producer(broker):
    producer = make_producer(broker)
    try:
        yield producer
    finally:
        producer.close(timeout=5)


def read_event(broker, topic, partition, offset, matches, seconds=15):
    """offset부터 읽어 matches가 참인 첫 이벤트를 돌려줍니다. 시간 안에 없으면 None입니다."""
    from kafka import KafkaConsumer, TopicPartition
    consumer = KafkaConsumer(bootstrap_servers=broker, group_id=None, enable_auto_commit=False)
    try:
        place = TopicPartition(topic, partition)
        consumer.assign([place])
        consumer.seek(place, offset)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            for batch in consumer.poll(timeout_ms=500).values():
                for message in batch:
                    event = json.loads(message.value)
                    if matches(event):
                        return event
        return None
    finally:
        consumer.close()
