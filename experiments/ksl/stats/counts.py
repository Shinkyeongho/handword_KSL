"""원장 문서를 Spark로 세어 단어별 누적, 1분, 상태별 건수를 만듭니다."""
from datetime import datetime, timezone

SCHEMA = 'class_id string, display_name string, status string, event_time timestamp'
WINDOW = '1 minute'


def count_events(spark, documents):
    """{컬렉션 이름: 문서 목록}을 돌려줍니다."""
    from pyspark.sql import functions as F
    values = [(row['class_id'], row['display_name'], row['status'], row['event_time'].replace(tzinfo=timezone.utc))
              for row in documents]
    frame = spark.createDataFrame(values, SCHEMA).cache()
    try:
        done = frame.filter(F.col('status') == 'completed')
        return {'word_totals': _word_totals(done), 'word_windows_1m': _word_windows(done),
                'status_totals': [{'_id': row.status, 'count': row['count']}
                                  for row in frame.groupBy('status').count().collect()]}
    finally:
        frame.unpersist()


def _word_totals(done):
    return [{'_id': row.class_id, 'class_id': row.class_id, 'display_name': row.display_name, 'count': row['count']}
            for row in done.groupBy('class_id', 'display_name').count().collect()]


def _word_windows(done):
    from pyspark.sql import functions as F
    counted = done.groupBy(F.window('event_time', WINDOW), 'class_id', 'display_name').count()
    edges = [F.col(f'window.{edge}').cast('double').alias(f'{edge}_epoch') for edge in ('start', 'end')]
    documents = []
    for row in counted.select('class_id', 'display_name', 'count', *edges).collect():
        start, end = (datetime.fromtimestamp(value, timezone.utc) for value in (row.start_epoch, row.end_epoch))
        documents.append({'_id': f'{start.isoformat()}|{row.class_id}', 'class_id': row.class_id,
                          'display_name': row.display_name, 'window_start': start, 'window_end': end,
                          'count': row['count']})
    return documents
