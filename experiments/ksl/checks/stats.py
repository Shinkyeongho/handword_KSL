"""Spark가 만든 통계가 원장을 직접 센 값과 같은지, 같은 이벤트를 다시 보내도 그대로인지 확인합니다."""
from datetime import timedelta

from ..common.kafka import SEND_TIMEOUT_SECONDS, opened_producer
from ..common.names import topics
from .progress import until

DUPLICATES = 3


def minute_of(row):
    """원장에 적힌 시각이 들어가는 1분 구간의 시작입니다."""
    return row['event_time'].replace(second=0, microsecond=0)


def word_counts(database, class_id, start):
    """(단어 누적, 1분 건수, 전체 완료)가 원장과 모두 같으면 돌려주고, 아직 다르면 None입니다."""
    total = database.word_totals.find_one({'_id': class_id})
    window = database.word_windows_1m.find_one({'class_id': class_id, 'window_start': start})
    completed = database.status_totals.find_one({'_id': 'completed'})
    word = {'status': 'completed', 'class_id': class_id}
    minute = {'event_time': {'$gte': start, '$lt': start + timedelta(minutes=1)}}
    expected = tuple(database.event_ledger.count_documents(where)
                     for where in (word, {**word, **minute}, {'status': 'completed'}))
    if total and window and completed and (total['count'], window['count'], completed['count']) == expected:
        return expected
    return None


def resend_completed(broker, prefix, row):
    """원장에 있는 완료 이벤트를 그대로 세 번 더 보내고 마지막 저장 위치를 돌려줍니다."""
    topic = topics(prefix)['completed']
    with opened_producer(broker) as producer:
        for _ in range(DUPLICATES):
            saved = producer.send(topic, key=row['sequence_id'].encode(),
                                  value=row['event']).get(timeout=SEND_TIMEOUT_SECONDS)
    return {'topic': topic, 'partition': saved.partition, 'offset': saved.offset}


def wait_read(database, place, seconds, message):
    """Spark가 그 위치까지 읽을 때까지 기다립니다."""
    def read():
        row = database.source_offsets.find_one({'_id': f"{place['topic']}:{place['partition']}"})
        return row if row and row['offset'] >= place['offset'] else None
    return until(read, seconds, message=message)
