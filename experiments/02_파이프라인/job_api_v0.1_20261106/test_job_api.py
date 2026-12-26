"""실행 중인 로컬 작업 API를 검사하고 결과를 저장합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.job_api import check_job_api, print_report
from ksl.models.predictor import SignFeaturePredictor

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--request', type=Path, default=HERE / 'examples/request.json')
    parser.add_argument('--model-dir', type=Path, default=HERE / 'model')
    args = parser.parse_args()
    engine = SignFeaturePredictor(args.model_dir)
    print_report(*check_job_api(args.port, engine, args.request, HERE / 'results'))


if __name__ == '__main__':
    main()
