"""Spark의 자바 쪽과 파이썬 작업 프로세스가 이 컴퓨터에서 실행되는지 확인합니다.

Spark가 멈추면 함께 멈추지 않도록, 실제 검사는 자식 프로세스에서 하고 제한 시간을 둡니다.
"""
import os
import subprocess
import sys

from ..common.commands import utf8_environment
from ..common.files import write_json
from ..common.folders import KSL_DATA, stamp

RESULT_FOLDER = KSL_DATA / 'spark_environment_checks'
SPARK_VERSION = '4.0.3'
SUCCESS = 'KSL_SPARK_SUCCESS'
TIMEOUT_SECONDS = 120
SCOPE = '로컬 Spark JVM·Python 워커 검사. Kafka 커넥터·스트리밍·MongoDB 집계는 미검증.'


def _local_session():
    from pyspark.sql import SparkSession
    # 이 검사 프로세스에만 적용하며 시스템 환경 변수는 바꾸지 않습니다.
    os.environ.update(PYSPARK_PYTHON=sys.executable, PYSPARK_DRIVER_PYTHON=sys.executable, SPARK_LOCAL_IP='127.0.0.1')
    settings = {'spark.driver.host': '127.0.0.1', 'spark.driver.bindAddress': '127.0.0.1', 'spark.ui.enabled': 'false',
                'spark.driver.memory': '512m', 'spark.sql.shuffle.partitions': '1',
                'spark.pyspark.python': sys.executable}
    builder = SparkSession.builder.appName('ksl-spark-environment-check').master('local[1]')
    for name, value in settings.items():
        builder = builder.config(name, value)
    return builder.getOrCreate()


def run_child():
    """자식 프로세스에서 실행하는 실제 검사입니다."""
    import pyspark
    spark = _local_session()
    try:
        spark.sparkContext.setLogLevel('ERROR')
        if pyspark.__version__ != SPARK_VERSION or spark.version != SPARK_VERSION:
            raise RuntimeError(f'버전 불일치: Python 패키지={pyspark.__version__}, JVM={spark.version}')
        print(f'[PASS] PySpark 패키지와 Spark JVM 버전 일치: {SPARK_VERSION}', flush=True)
        count = spark.range(10).count()
        if count != 10:
            raise RuntimeError(f'JVM 계산 결과 불일치: {count}')
        print('[PASS] Spark JVM 계산: 10행', flush=True)
        values = spark.sparkContext.parallelize([1, 2, 3], 1).map(lambda x: x * 2).collect()
        if values != [2, 4, 6]:
            raise RuntimeError(f'Python 워커 결과 불일치: {values}')
        print('[PASS] Python 워커 계산: [2, 4, 6]', flush=True)
        print(SUCCESS, flush=True)
    finally:
        spark.stop()


def _stop(process):
    """이번 검사에서 만든 프로세스와 그 자식만 끝냅니다."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=15)
    else:
        process.kill()
    try:
        return process.communicate(timeout=10)[0]
    except subprocess.TimeoutExpired:
        process.kill()
        return '검사 시간 초과. 자식 프로세스 종료도 지연되었습니다.'


def check(script):
    """script를 --child로 실행해 (통과 여부, 기록, 전체 출력, 결과 폴더)를 돌려줍니다."""
    output = RESULT_FOLDER / stamp()
    output.mkdir(parents=True)
    print(f'Spark 실행 검사 시작. 첫 실행은 시간이 걸릴 수 있습니다. 최대 {TIMEOUT_SECONDS}초 대기합니다.', flush=True)
    process = subprocess.Popen([sys.executable, str(script), '--child'], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                               env=utf8_environment(PYTHONUNBUFFERED='1'))
    timed_out = False
    try:
        text, _ = process.communicate(timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        timed_out = True
        text = _stop(process)
    success = not timed_out and process.returncode == 0 and SUCCESS in text
    (output / 'spark_check.log').write_text(text, encoding='utf-8')
    record = {'success': success, 'timed_out': timed_out, 'exit_code': process.returncode,
              'python_version': sys.version, 'python_executable': sys.executable,
              'java_home': os.environ.get('JAVA_HOME'), 'spark_home': os.environ.get('SPARK_HOME'),
              'checks': [line for line in text.splitlines() if line.startswith('[PASS]')], 'scope': SCOPE}
    write_json(output / 'spark_check.json', record, allow_nan=True)
    return record, text, output
