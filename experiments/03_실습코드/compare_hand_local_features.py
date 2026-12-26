"""사전에 정한 세 특징 구성을 학습·검증 데이터로 비교. 테스트 평가는 생략."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.models.variants import compare_variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=KSL_DATA / 'mediapipe_baseline_v1')
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'feature_experiments')
    parser.add_argument('--probe-report', type=Path, help='이미 관찰한 오답의 참고 비교. 검증 점수에 포함하지 않음')
    parser.add_argument('--probe-truth', help='참고 영상의 사용자 확인 정답')
    args = parser.parse_args()
    if bool(args.probe_report) != bool(args.probe_truth):
        raise ValueError('참고 예측 기록과 실제 단어를 함께 지정하세요.')
    path = compare_variants(args.dataset, args.output, args.probe_report, args.probe_truth)
    print('비교 결과:', path.resolve())
    print('테스트 재평가·기존 모델 변경 없음. 별도 모델의 입력 규약이 달라 기존 예측 도구에 바로 연결하지 마세요.')


if __name__ == '__main__':
    main()
