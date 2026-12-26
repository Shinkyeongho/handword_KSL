"""Spark JVM·Python 워커 실행 확인. Kafka나 기존 DB는 변경하지 않습니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.checks.spark_environment import TIMEOUT_SECONDS, check, run_child

LAST_LINES = 25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    if args.child:
        run_child()
        return
    record, text, output = check(Path(__file__).resolve())
    if record['success']:
        print('\n=== Spark 실행 검사 통과 ===')
        for line in record['checks']:
            print(line)
    else:
        print('\n=== Spark 실행 검사 실패 ===')
        if record['timed_out']:
            print(f'{TIMEOUT_SECONDS}초 대기 시간이 초과되었습니다.')
        print('\n'.join(text.splitlines()[-LAST_LINES:]))
    print('검사 기록:', output / 'spark_check.json')
    print('상세 로그:', output / 'spark_check.log')
    if not record['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
