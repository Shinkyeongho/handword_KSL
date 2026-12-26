"""보고서에서 읽은 값이 계산에 쓸 수 있는 값인지 확인합니다."""
from datetime import datetime


def nonnegative_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return value


def timestamp_span_seconds(start, end):
    """시간대가 적힌 두 시각의 차이(초)입니다."""
    start, end = (datetime.fromisoformat(value.replace('Z', '+00:00')) for value in (start, end))
    if start.utcoffset() is None or end.utcoffset() is None:
        raise ValueError('Timezone-aware timestamps required')
    seconds = (end - start).total_seconds()
    if seconds < 0:
        raise ValueError('End timestamp precedes start')
    return seconds
