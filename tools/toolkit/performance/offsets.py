"""Kafka 끝 위치와 Spark가 처리한 위치의 차이입니다. 둘 다 '다음에 읽을 위치'입니다."""
from .values import nonnegative_int


def _place(row):
    topic, partition = row['topic'], nonnegative_int(row['partition'], 'partition')
    if not isinstance(topic, str) or not topic:
        raise ValueError('Nonempty topic required')
    return topic, partition


def _lag(row):
    """처리한 위치를 모르면 0이 아니라 None입니다."""
    end = nonnegative_int(row['kafka_end_offset_exclusive'], 'kafka_end_offset_exclusive')
    processed = row.get('spark_success_end_offset_exclusive')
    if processed is None:
        return None
    processed = nonnegative_int(processed, 'spark_success_end_offset_exclusive')
    if processed > end:
        raise ValueError('Processed offset exceeds end; inspect snapshot scope or reset')
    return end - processed


def offset_lag(rows):
    """파티션별 차이와 합계입니다. 하나라도 모르면 합계도 None입니다."""
    lags = {}
    for row in rows:
        place = _place(row)
        if place in lags:
            raise ValueError('Duplicate topic/partition snapshot')
        lags[place] = _lag(row)
    known = lags and None not in lags.values()
    return {
        'partitions': [{'topic': topic, 'partition': partition, 'offset_lag': lag}
                       for (topic, partition), lag in lags.items()],
        'total_offset_lag': sum(lags.values()) if known else None,
        'unit': 'offset positions; not a count of unique application events',
    }


def audit_snapshot(snapshot):
    return offset_lag(snapshot['partitions'])
