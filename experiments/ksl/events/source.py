"""Kafka 토픽을 어디서부터 읽을지 정합니다. load(spark, broker)가 있으면 다른 방법으로 바꿀 수 있습니다."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json


def _load(reader, broker, options):
    return reader.format('kafka').option('kafka.bootstrap.servers', broker).options(**options).load()


@dataclass(frozen=True)
class WholeTopic:
    """토픽의 처음부터 계속 읽습니다."""
    topic: str

    def load(self, spark, broker):
        return _load(spark.readStream, broker, {'subscribe': self.topic, 'startingOffsets': 'earliest'})


@dataclass(frozen=True)
class RecentMinutes:
    """팀 토픽을 최근 몇 분 전부터 읽습니다. 없는 토픽을 새로 만들지 않습니다."""
    topic: str
    minutes: int

    def load(self, spark, broker):
        start = datetime.now(timezone.utc) - timedelta(minutes=self.minutes)
        return _load(spark.readStream, broker, {
            'subscribe': self.topic, 'startingTimestamp': str(int(start.timestamp() * 1000)),
            'startingOffsetsByTimestampStrategy': 'latest', 'kafka.allow.auto.create.topics': 'false',
            'maxOffsetsPerTrigger': '5000'})


@dataclass(frozen=True)
class ExactOffsets:
    """지정한 위치의 메시지만 한 번 읽습니다."""
    topic: str
    partition: int
    offsets: tuple

    def load(self, spark, broker):
        from pyspark.sql import functions as F

        def place(offset):
            return json.dumps({self.topic: {str(self.partition): offset}})
        records = _load(spark.read, broker, {
            'assign': json.dumps({self.topic: [self.partition]}), 'startingOffsets': place(min(self.offsets)),
            'endingOffsets': place(max(self.offsets) + 1), 'kafka.allow.auto.create.topics': 'false'})
        return records.where(F.col('offset').isin(*self.offsets))
