"""실제 MongoDB와 HTTP 서버로 검사. 에이전트 검증용 별도 DB 사용."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.mongo_jobs import check_integration
from ksl.models.predictor import SignFeaturePredictor

HERE = Path(__file__).resolve().parent


def main():
    engine = SignFeaturePredictor(HERE / 'model')
    for name in check_integration(engine, HERE / 'examples/request.json', HERE / 'results'):
        print('[PASS]', name)


if __name__ == '__main__':
    main()
