"""학습 이벤트가 Kafka에서 MongoDB까지 가는지 확인하는 네 가지 검사입니다."""
import subprocess
import sys

from .attempt import example, validate_attempt
from .team import to_attempt
from .topics import ATTEMPT_TOPIC, producer_client, publish

WAIT_EXTERNAL = 120
WAIT_EXAMPLE = 75
OFFSET_NOT_SAVED = 'MongoDB에 저장된 처리 오프셋을 확인하지 못했습니다.'


def print_received(topic, partition, offsets, event_id):
    print(f'[PASS] 팀 Kafka 수신: {topic} / 파티션 {partition} / 오프셋 {offsets}', flush=True)
    print(f'[PASS] MongoDB 원장·누적·1분·5분 집계 각각 1건 / event_id: {event_id}', flush=True)


def check_exact_offsets(stream, source, event_id):
    """지정한 위치의 메시지들이 모두 같은 이벤트이고 한 건으로 저장되는지 봅니다."""
    rows = sorted(stream.events.collect(), key=lambda row: row.offset)
    expected = sorted(source.offsets)
    if [row.offset for row in rows] != expected:
        raise ValueError('지정한 오프셋에서 동일한 event_id를 모두 확인하지 못했습니다.')
    attempts = [stream.wire.to_attempt(row) for row in rows]
    if any(attempt != attempts[0] for attempt in attempts) or len({row.user_id for row in rows}) != 1:
        raise ValueError('같은 event_id의 Kafka 레코드 내용 또는 user_id가 서로 다릅니다.')
    stream.save(rows)
    stream.store.verify(attempts[0])
    if not stream.store.reached(source.partition, expected[-1]):
        raise AssertionError(OFFSET_NOT_SAVED)
    print_received(source.topic, source.partition, expected, event_id)


def check_live_team(stream, source, event_id):
    """팀이 발행한 이벤트가 최근 메시지 안에 있으면 저장하고 확인합니다."""
    print(f'팀 이벤트 수신 대기: {source.topic} / event_id: {event_id} / 최근 {source.minutes}분부터', flush=True)
    stream.start()
    try:
        stream.wait(lambda: stream.last_saved, WAIT_EXTERNAL,
                    '지정한 이벤트를 찾지 못했습니다. 팀에서 알려준 토픽, event_id와 발행 시각을 확인하세요.')
        attempt, partition, offset = stream.last_saved
        stream.store.verify(attempt)
        if not stream.store.reached(partition, offset):
            raise AssertionError(OFFSET_NOT_SAVED)
        print_received(source.topic, partition, offset, event_id)
    finally:
        stream.stop()


def check_example(stream, broker, run_id):
    """합성 이벤트를 보내 재전송, 구간 경계, 다시 시작을 차례로 확인합니다."""
    first = example(f'{run_id}-1', run_id=run_id)
    with producer_client(broker) as producer:
        def check(event, count, label):
            event = validate_attempt(event)
            sent = publish(producer, ATTEMPT_TOPIC, event)
            stream.wait(lambda: stream.store.reached(sent.partition, sent.offset), WAIT_EXAMPLE,
                        f'{label}: Kafka 오프셋 {sent.offset}의 저장 완료를 확인하지 못했습니다.')
            stream.store.verify_example(count)
            print(f'[PASS] {label} / 원장·누적 {count}건 / 1분·5분 구간 일치', flush=True)
        query_id = stream.start().id
        try:
            check(first, 1, '첫 기록 저장')
            check(first, 1, '같은 ID 재전송')
            second = {**first, 'event_id': f'{run_id}-2', 'occurred_at': '2026-11-20T01:01:00Z'}
            check(second, 2, '1분 경계에 새 ID 추가')
            stream.settle()
        finally:
            stream.stop()
        stream.store.verify_example(2)
        try:
            if stream.start().id != query_id:
                raise AssertionError('같은 체크포인트에서 스트리밍 쿼리가 복구되지 않았습니다.')
            print('[PASS] 같은 체크포인트 쿼리 재시작 / 기존 2건과 구간 유지', flush=True)
            check(first, 2, '재시작 후 같은 ID 재전송')
            third = {**first, 'event_id': f'{run_id}-3', 'occurred_at': '2026-11-20T01:05:00Z'}
            check(third, 3, '재시작 후 5분 경계에 새 ID 추가')
            stream.settle()
        finally:
            stream.stop()


def publish_in_child(script, event_id, broker):
    """이 검사와 다른 프로세스에서 이벤트 하나를 발행합니다."""
    subprocess.run([sys.executable, '-B', str(script), '--publish-id', event_id, '--broker', broker],
                   check=True, timeout=35)


class RequestedCheck:
    """밖에서 발행하거나 모의 API로 보낸 이벤트 하나를 확인합니다. request가 있으면 다시 보내 볼 수 있습니다."""

    def __init__(self, stream, topic, expected, request=None):
        self.stream = stream
        self.store = stream.store
        self.topic = topic
        self.expected = expected
        self.request = request

    @property
    def event_id(self):
        return self.expected['event_id']

    def run(self, publish_first=None):
        """publish_first는 쿼리를 켠 뒤에 이벤트를 발행하는 함수입니다."""
        if self.store.contains(self.event_id):
            raise ValueError('이전에 사용한 검사 ID입니다. 새 ID를 사용하세요.')
        self.stream.start()
        try:
            status = '수신 검사' if self.request and self.request.team else '외부 발행 대기'
            print(f'{status}: {self.topic} / event_id: {self.event_id}', flush=True)
            if publish_first:
                publish_first()
            self._wait_saved(self.request.receipt if self.request else None)
            self.store.verify(self.expected)
            if self.request and self.request.repeated:
                self._repeat()
            self.stream.settle()
        finally:
            self.stream.stop()
        label = '모의 API → Kafka → Spark' if self.request else '외부 발행'
        print(f'[PASS] {label} → MongoDB 원장·누적·1분·5분 집계', flush=True)

    def _wait_saved(self, receipt):
        def saved():
            if receipt is None:
                return self.store.any_offset()
            return self.store.stopped_at(receipt['partition'], receipt['offset'])
        self.stream.wait(saved, WAIT_EXTERNAL, '지정 이벤트의 오프셋이 MongoDB에 기록되지 않았습니다.')

    def _repeat(self):
        """같은 이벤트를 다시 보내고, 이어서 같은 사용자의 새 이벤트를 보냅니다."""
        print('[PASS] 첫 이벤트 / 원장·누적·1분·5분 각각 1건', flush=True)
        first = self.request.receipt
        again = self._send_while_stopped(first) if self.request.restart else self._send_again(first)
        self._wait_saved(again)
        self.store.verify(self.expected)
        print(f"[PASS] 같은 event_id 재전송 / 오프셋 {again['offset']} / 각각 1건 유지", flush=True)
        event = self.request.next_event
        added = self.request.send_next()
        if added['event_id'] != event['event_id'] or added['offset'] <= again['offset']:
            raise AssertionError('새 이벤트가 다음 Kafka 오프셋에 발행되지 않았습니다.')
        self._wait_saved(added)
        self.store.verify(self.expected, to_attempt(event))
        print(f"[PASS] 같은 user_id의 새 event_id / 오프셋 {added['offset']} / 각각 2건", flush=True)

    def _send_again(self, first):
        again = self.request.send()
        if again['event_id'] != self.event_id or again['offset'] <= first['offset']:
            raise AssertionError('같은 이벤트가 새 Kafka 오프셋으로 재전송되지 않았습니다.')
        return again

    def _send_while_stopped(self, first):
        """Spark를 끈 동안 다시 보내고, 같은 체크포인트로 켰을 때 이어서 읽는지 봅니다."""
        self.stream.settle()
        before = self.stream.query
        query_id, run_id = before.id, before.runId
        self.stream.stop()
        again = self._send_again(first)
        if not self.store.stopped_at(first['partition'], first['offset']):
            raise AssertionError('Spark 중지 중에 처리 오프셋이 변경됐습니다.')
        print(f"[PASS] Spark 중지 중 재전송 / Kafka 오프셋 {again['offset']} / 저장 오프셋 유지", flush=True)
        now = self.stream.start()
        if now.id != query_id or now.runId == run_id:
            raise AssertionError('같은 Spark 체크포인트에서 새 실행을 복구하지 못했습니다.')
        print('[PASS] 같은 Spark 체크포인트에서 스트리밍 쿼리 재시작', flush=True)
        return again
