"""고른 이벤트를 원장과 통계에 저장하는 Spark 스트리밍 쿼리를 켜고 끕니다."""
from pathlib import Path
import time

from .spark import count_attempts


class AttemptStream:
    """checkpoint가 같으면 껐다 켜도 이어서 읽습니다. last_saved는 마지막으로 저장한 이벤트와 위치입니다."""

    def __init__(self, spark, events, wire, store, checkpoint):
        self.spark = spark
        self.events = events
        self.wire = wire
        self.store = store
        self.checkpoint = Path(checkpoint).as_uri()
        self.query = None
        self.last_saved = None

    def start(self):
        self.query = self.events.writeStream.foreachBatch(self._save_batch) \
            .option('checkpointLocation', self.checkpoint).start()
        return self.query

    def stop(self):
        self.query.stop()

    def settle(self):
        """지금까지 도착한 이벤트를 모두 저장할 때까지 기다립니다."""
        self.query.processAllAvailable()

    def _save_batch(self, batch, batch_id):
        self.save(batch.collect())

    def save(self, rows):
        """행을 원장에 넣고, 원장 전체로 통계를 다시 세어 저장합니다."""
        if not rows:
            return
        offsets = {}
        for row in rows:
            attempt = self.wire.to_attempt(row)
            self.store.add(attempt)
            offsets[row.partition] = max(row.offset, offsets.get(row.partition, -1))
        self.store.save_counts(count_attempts(self.spark, self.store.samples()))
        self.store.save_offsets(offsets)
        self.last_saved = attempt, row.partition, offsets[row.partition]

    def wait(self, found, seconds, message):
        """found가 참이 될 때까지 기다립니다. 쿼리가 오류로 멈추면 바로 알립니다."""
        wait_for(self.query, found, seconds, message)


def wait_for(query, found, seconds, message):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if query.exception() is not None:
            raise RuntimeError(str(query.exception()))
        if found():
            return
        time.sleep(.5)
    raise TimeoutError(message() if callable(message) else message)
