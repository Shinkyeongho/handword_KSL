"""작업 문서에 적어 둔 '보낼 이벤트'를 Kafka로 보내는 스레드입니다(Outbox 방식).

작업 저장과 이벤트 기록을 한 문서에 함께 남기므로, Kafka가 꺼져 있어도 이벤트를 잃지 않습니다.
"""
import logging
import threading

from ..common.kafka import SEND_TIMEOUT_SECONDS, make_producer
from ..common.names import topics
from .events import request_event, result_event
from .records import now

INTERVAL_SECONDS = .5
EVENTS = {'request': request_event, 'result': result_event}


class OutboxPublisher:
    """아직 보내지 않은 이벤트를 하나씩 찾아 보내고, Kafka의 확인을 받은 뒤 보냈다고 표시합니다."""

    def __init__(self, collection, broker, prefix, connect=make_producer):
        self.collection = collection
        self.broker = broker
        self.topics = topics(prefix)
        self.connect = connect
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._loop, name='outbox', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def _loop(self):
        producer = None
        try:
            while not self.stop_event.is_set():
                try:
                    if producer is None:
                        producer = self.connect(self.broker, retries=3, max_block_ms=5000, request_timeout_ms=10000)
                    self.publish_once(producer)
                except Exception:
                    logging.warning('Outbox 발행 대기: MongoDB·Kafka 연결을 확인하세요. 기록은 삭제하지 않습니다.')
                    producer = _discard(producer)
                self.stop_event.wait(INTERVAL_SECONDS)
        finally:
            if producer is not None:
                producer.close(timeout=2)

    def publish_once(self, producer):
        """요청과 결과 이벤트를 하나씩 보냅니다."""
        for kind, make_event in EVENTS.items():
            if self.stop_event.is_set():
                return
            row = self.collection.find_one({f'outbox.{kind}.published': False})
            if row is not None:
                self._send(producer, kind, row, make_event(row))

    def _send(self, producer, kind, row, event):
        topic = self.topics[event['event_type']]
        saved = producer.send(topic, key=row['_id'].encode(), value=event).get(timeout=SEND_TIMEOUT_SECONDS)
        # 확인을 받고 표시하기 전에 종료되면 같은 event_id가 다시 발행될 수 있습니다.
        place = f'outbox.{kind}'
        self.collection.update_one(
            {'_id': row['_id'], f'{place}.event_id': event['event_id']},
            {'$set': {f'{place}.published': True, f'{place}.published_at': now(),
                      f'{place}.partition': saved.partition, f'{place}.offset': saved.offset}})


def _discard(producer):
    """오류가 난 연결을 닫고, 다음 차례에 새로 연결하게 None을 돌려줍니다."""
    if producer is not None:
        try:
            producer.close(timeout=1)
        except Exception:
            pass
    return None
