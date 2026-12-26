"""같은 이벤트가 두 번 와도 Spark가 시도 한 건으로 세는지, 저장소 없이 메모리에서 확인합니다."""
from pathlib import Path
import tempfile
from uuid import uuid4

from .attempt import VERSION, example
from .source import WholeTopic
from .spark import download_package, local_session
from .stream import wait_for
from .topics import STREAM_TOPIC, prepare_topic, producer_client, publish

TABLE = 'learning_attempt_test'
COLUMNS = ('schema_version INT, run_id STRING, event_id STRING, target_word STRING, predicted_word STRING, '
           'occurred_at TIMESTAMP')
TIMEOUT_SECONDS = 60


def _attempts(spark, broker, run_id):
    """이번 검사에서 보낸 이벤트만, 이벤트 ID마다 몇 번 왔는지 셉니다."""
    from pyspark.sql import functions as F
    events = WholeTopic(STREAM_TOPIC).load(spark, broker) \
        .select(F.from_json(F.col('value').cast('string'), COLUMNS).alias('event')).select('event.*')
    filled = [F.col(name).isNotNull() for name in ('event_id', 'target_word', 'occurred_at')]
    scope = (F.col('run_id') == run_id) & (F.col('schema_version') == VERSION)
    for condition in filled:
        scope = scope & condition
    return events.where(scope).groupBy('event_id', 'target_word').count()


class DeliveryCheck:
    """받은 횟수와 고유한 시도 수를 함께 봅니다. 재전송을 실제로 읽은 뒤에만 통과합니다."""

    def __init__(self, spark, query, producer):
        self.spark = spark
        self.query = query
        self.producer = producer

    def _counts(self):
        """{단어: (받은 횟수, 고유 시도 수)}입니다."""
        from pyspark.sql import functions as F
        rows = self.spark.table(TABLE).groupBy('target_word') \
            .agg(F.count('*').alias('unique'), F.sum('count').alias('deliveries')).collect()
        return {row.target_word: (row.deliveries, row.unique) for row in rows}

    def send(self, event, deliveries, unique, label):
        publish(self.producer, STREAM_TOPIC, event)
        expected = (deliveries, unique)
        wait_for(self.query, lambda: self._counts() == {'커피': expected}, TIMEOUT_SECONDS,
                 lambda: f'{label}: 예상 {expected}, 실제 {self._counts()}')
        print(f'[PASS] {label} / 수신 {deliveries}회 / 고유 시도 {unique}건', flush=True)


def check_delivery(broker):
    """이벤트를 세 번 보내며 확인합니다."""
    run_id = uuid4().hex
    prepare_topic(broker, STREAM_TOPIC)
    spark = local_session('KSL synthetic learning attempts', download_package())
    try:
        with tempfile.TemporaryDirectory(prefix='ksl-learning-', ignore_cleanup_errors=True) as folder:
            query = _attempts(spark, broker, run_id).writeStream.format('memory').queryName(TABLE) \
                .outputMode('complete').option('checkpointLocation', Path(folder).as_uri()).start()
            try:
                with producer_client(broker) as producer:
                    check = DeliveryCheck(spark, query, producer)
                    first = example(f'{run_id}-1', run_id=run_id, occurred_at='2026-11-20T01:00:00Z')
                    check.send(first, 1, 1, '첫 이벤트')
                    check.send(first, 2, 1, '같은 ID 재전송')
                    check.send({**first, 'event_id': f'{run_id}-2'}, 3, 2, '새 ID 추가')
            finally:
                query.stop()
    finally:
        spark.stop()
