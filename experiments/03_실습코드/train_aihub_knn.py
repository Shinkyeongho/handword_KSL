"""NumPy kNN baseline: choose k on validation only, then evaluate the held-out test."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, require_empty
from ksl.models.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=KSL_DATA / 'aihub_baseline_v1')
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'knn_baseline_v1')
    args = parser.parse_args()
    require_empty(args.output, '이름이 같은 학습 결과가 있습니다. 기존 결과 확인 또는 다른 --output 경로를 사용하세요.')
    report = train(args.dataset, args.output)
    print('\n=== kNN 기준선 결과 ===')
    print(f"선택 k: {report['selected_k']} / 학습: {report['train_samples']}개")
    for title, name in (('검증', 'validation'), ('테스트', 'test')):
        score = report[name]
        print(f"{title}: {score['correct']}/{score['samples']} ({score['accuracy']:.1%})")
    print(f"테스트 Macro F1: {report['test']['macro_f1']:.3f}")
    print(f'결과 폴더: {args.output.resolve()}')
    print('8개 임시 클래스의 작은 보류 데이터 평가입니다. 앱 실사용 정확도나 unknown 성능이 아닙니다.')


if __name__ == '__main__':
    main()
