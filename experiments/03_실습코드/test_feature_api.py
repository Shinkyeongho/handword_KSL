"""로컬 API의 상태·정상 추론·잘못된 입력 거부를 확인하고 기록."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.checks.feature_api import check_feature_api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8765')
    parser.add_argument('--request', type=Path)
    args = parser.parse_args()
    checks, result, output = check_feature_api(args.base_url, args.request)
    print('\n=== 로컬 API 검사 완료 ===')
    for check in checks:
        print(check['check'], ': 통과 / HTTP', check['http_status'])
    print('단어 후보:', result['candidate']['display_name'])
    print('저장:', output.resolve())


if __name__ == '__main__':
    main()
