"""Kafka의 결과 이벤트를 계속 읽어 원장과 통계를 갱신하는 Spark 작업입니다."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile

from ..common.files import read_json, to_json
from ..common.mongo import connect
from ..common.names import topics
from .counts import count_events
from .event_rules import EventRules
from .ledger import StatsLedger

SPARK_VERSION = '4.0.3'
KAFKA_PACKAGE = f'org.apache.spark:spark-sql-kafka-0-10_2.13:{SPARK_VERSION}'
DEFINITION = 'publish-time-1m-rebuild-v1'
COLUMNS = ('topic', 'partition', 'offset', 'CAST(timestamp AS DOUBLE) AS event_epoch',
           'CAST(value AS STRING) AS value')


@dataclass(frozen=True)
class StatsStream:
    """집계 작업 하나의 설정입니다. 특징용과 영상용은 이 값만 다릅니다."""
    app_name: str
    rules: EventRules
    broker: str
    prefix: str
    database: str
    checkpoint: Path

    @property
    def binding(self):
        return {'broker': self.broker, 'prefix': self.prefix, 'database': self.database, 'definition': DEFINITION}

    @property
    def source_options(self):
        names = topics(self.prefix)
        return {'kafka.bootstrap.servers': self.broker, 'subscribe': f"{names['completed']},{names['failed']}",
                'startingOffsets': 'earliest', 'failOnDataLoss': 'true', 'maxOffsetsPerTrigger': '100'}


def spark_session(app_name):
    """이 컴퓨터에서만 실행되는 Spark를 켭니다."""
    from pyspark.sql import SparkSession
    os.environ.update(PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable,
                      SPARK_LOCAL_IP='127.0.0.1', SPARK_LOCAL_HOSTNAME='localhost')
    settings = {'spark.driver.host': '127.0.0.1', 'spark.driver.bindAddress': '127.0.0.1',
                'spark.ui.enabled': 'false', 'spark.driver.memory': '768m', 'spark.sql.shuffle.partitions': '1',
                'spark.sql.session.timeZone': 'UTC',
                'spark.jars.ivy': str(Path(tempfile.gettempdir()) / f'ksl-spark-ivy-{SPARK_VERSION}'),
                'spark.jars.packages': KAFKA_PACKAGE}
    builder = SparkSession.builder.master('local[1]').appName(app_name)
    for name, value in settings.items():
        builder = builder.config(name, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    if spark.version != SPARK_VERSION:
        raise RuntimeError(f'Spark {SPARK_VERSION}을 사용하세요.')
    return spark


def bind_checkpoint(folder, settings):
    """체크포인트를 다른 브로커·토픽·DB에 섞어 쓰지 않도록, 처음 쓴 설정을 함께 저장합니다."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'ksl_binding.json'
    if not path.exists():
        path.write_text(to_json(settings), encoding='utf-8')
    elif read_json(path) != settings:
        raise ValueError('체크포인트 설정이 다릅니다. 이전 체크포인트를 삭제하지 말고 새 경로를 지정하세요.')


class BatchHandler:
    """Spark가 읽은 묶음마다 원장에 넣고, 원장 전체로 통계를 다시 계산합니다.

    건수를 더하지 않고 다시 세므로, 통계를 쓰다가 멈춰도 다음 실행에서 맞는 값으로 돌아옵니다.
    """

    def __init__(self, spark, ledger):
        self.spark = spark
        self.ledger = ledger

    def __call__(self, batch, batch_id):
        rows = batch.selectExpr(*COLUMNS).collect()
        for row in rows:
            self.ledger.add(row, batch_id)
        documents = self.ledger.documents()
        if documents:
            self.ledger.save_counts(count_events(self.spark, documents), batch_id)
        self.ledger.save_progress(rows, batch_id, len(documents))
        print(f'집계 완료: batch={batch_id}, 입력={len(rows)}, 고유 결과={len(documents)}', flush=True)


def run_stream(stream, once=False):
    """once면 지금까지 쌓인 이벤트만 처리하고, 아니면 Ctrl+C를 누를 때까지 5초마다 처리합니다."""
    spark = spark_session(stream.app_name)
    client = connect()
    ledger = StatsLedger(client[stream.database], stream.rules)
    bind_checkpoint(stream.checkpoint, stream.binding)
    trigger = {'availableNow': True} if once else {'processingTime': '5 seconds'}
    try:
        source = spark.readStream.format('kafka').options(**stream.source_options).load()
        writer = source.writeStream.foreachBatch(BatchHandler(spark, ledger))
        query = writer.option('checkpointLocation', str(stream.checkpoint)).trigger(**trigger).start()
        print(f'Spark 집계 시작: {stream.database} / 종료 Ctrl+C', flush=True)
        query.awaitTermination()
    except KeyboardInterrupt:
        pass
    finally:
        for query in spark.streams.active:
            query.stop()
        client.close()
        spark.stop()
