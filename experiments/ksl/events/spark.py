"""학습 이벤트 검사용 Spark를 켜고, 단어별 누적과 1분·5분 건수를 셉니다."""
import os
from pathlib import Path
import sys
import tempfile

from ..stats.stream import KAFKA_PACKAGE, SPARK_VERSION

WINDOW_MINUTES = (1, 5)
IVY_FOLDER = Path(tempfile.gettempdir()) / f'ksl-spark-ivy-{SPARK_VERSION}'
KAFKA_JARS = (
    'com.google.code.findbugs_jsr305-3.0.0.jar',
    'org.apache.commons_commons-pool2-2.12.0.jar',
    'org.apache.hadoop_hadoop-client-api-3.4.1.jar',
    'org.apache.hadoop_hadoop-client-runtime-3.4.1.jar',
    'org.apache.kafka_kafka-clients-3.9.1.jar',
    'org.apache.spark_spark-sql-kafka-0-10_2.13-4.0.3.jar',
    'org.apache.spark_spark-token-provider-kafka-0-10_2.13-4.0.3.jar',
    'org.lz4_lz4-java-1.8.0.jar',
    'org.scala-lang.modules_scala-parallel-collections_2.13-1.2.0.jar',
    'org.slf4j_slf4j-api-2.0.16.jar',
    'org.xerial.snappy_snappy-java-1.1.10.7.jar',
)
LOCAL_DRIVER = {'spark.driver.host': '127.0.0.1', 'spark.driver.bindAddress': '127.0.0.1'}


def kafka_package():
    """이미 내려받은 커넥터 파일이 모두 있으면 그대로 쓰고, 없으면 내려받게 합니다."""
    paths = [IVY_FOLDER / 'jars' / name for name in KAFKA_JARS]
    if all(path.is_file() for path in paths):
        return {'spark.jars': ','.join(path.as_uri().replace('file:', 'local:', 1) for path in paths)}
    return download_package()


def download_package():
    return {'spark.jars.packages': KAFKA_PACKAGE}


def local_session(app_name, settings):
    """이 컴퓨터에서 작업 두 개를 함께 실행하는 Spark를 켭니다."""
    from pyspark.sql import SparkSession
    os.environ.update(PYSPARK_PYTHON=sys.executable, SPARK_LOCAL_IP='127.0.0.1', SPARK_LOCAL_HOSTNAME='localhost')
    builder = SparkSession.builder.master('local[2]').appName(app_name)
    common = {'spark.ui.enabled': 'false', 'spark.sql.shuffle.partitions': '1', 'spark.sql.session.timeZone': 'UTC',
              'spark.jars.ivy': str(IVY_FOLDER)}
    for name, value in {**common, **settings}.items():
        builder = builder.config(name, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    return spark


def count_attempts(spark, samples):
    """[(단어, 시각)]을 세어 돌려줍니다. window_minutes가 0인 행은 누적, 나머지는 시간 구간별 건수입니다."""
    from pyspark.sql import functions as F
    attempts = spark.createDataFrame(samples, 'target_word string, occurred_at string') \
        .withColumn('event_time', F.to_timestamp('occurred_at'))
    empty = F.lit(None).cast('long')
    counts = attempts.groupBy('target_word').count().select(
        'target_word', 'count', F.lit(0).alias('window_minutes'), empty.alias('start_epoch'), empty.alias('end_epoch'))
    for minutes in WINDOW_MINUTES:
        grouped = attempts.groupBy('target_word', F.window('event_time', f'{minutes} minutes')).count()
        counts = counts.unionByName(grouped.select(
            'target_word', 'count', F.lit(minutes).alias('window_minutes'),
            *(F.col(f'window.{edge}').cast('long').alias(f'{edge}_epoch') for edge in ('start', 'end'))))
    return counts.collect()
