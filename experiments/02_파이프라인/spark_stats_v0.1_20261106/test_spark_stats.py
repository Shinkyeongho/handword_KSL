"""새 인식 요청 하나와 같은 완료 이벤트 재전달로 Spark 통계를 검사합니다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.job_stats import check_job_stats

HERE = Path(__file__).resolve().parent
PORT = 8768


def main():
    print('검사 기록:', check_job_stats(PORT, HERE / 'examples/request.json', HERE / 'results'))


if __name__ == '__main__':
    main()
