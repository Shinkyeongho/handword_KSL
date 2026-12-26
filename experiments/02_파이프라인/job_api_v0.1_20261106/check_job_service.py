"""실패·대기열·재시작 복구를 통제된 추론 함수로 검사합니다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.job_service import check_sqlite_service
from ksl.checks.progress import finish

HERE = Path(__file__).resolve().parent


def main():
    checks = check_sqlite_service()
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    finish(results, 'service_checks.json', {'passed': checks, 'count': len(checks)})
    for name in checks:
        print('[PASS]', name)


if __name__ == '__main__':
    main()
