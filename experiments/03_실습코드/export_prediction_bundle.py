"""좌표·전처리·두 모델 입력·예측을 하나의 실험 기록 JSON으로 저장."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, latest
from ksl.predictions.bundle import save_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, help='두 모델 비교 결과 JSON. 생략 시 최신 파일')
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'prediction_bundles')
    args = parser.parse_args()
    comparison = args.comparison or latest(
        (KSL_DATA / 'new_video_predictions').glob('*/feature_comparison_*.json'), '먼저 두 모델 비교를 실행하세요.')
    bundle, output = save_bundle(comparison, args.output)
    print('\n=== 통합 실험 JSON 저장 완료 ===')
    print('원시 손 검출 프레임:', len(bundle['raw_hand_tracking']['frames']))
    print('정규화 좌표 크기:', bundle['preprocessed']['shape'])
    print('기존 모델 입력:', bundle['model_inputs']['original']['shape'])
    print('분리 모델 입력:', bundle['model_inputs']['experimental']['shape'])
    print('미검출 null 변환·두 모델 예측 재현·재읽기 검사: 통과')
    print('저장:', output.resolve())
    print('원본 파일 변경·재학습·외부 업로드 없음.')


if __name__ == '__main__':
    main()
