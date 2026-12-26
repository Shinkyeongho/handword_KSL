"""카메라 없이 전처리 특징 JSON을 받아 실험용 단어 후보 반환."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import read_json
from ksl.common.folders import KSL_DATA
from ksl.predictions.feature_json import Replay, find_model, latest_cold_comparison, replay_from_comparison, run


def choose_request(args):
    if args.example_cold:
        return replay_from_comparison(latest_cold_comparison(args.data_root))
    if args.from_comparison:
        return replay_from_comparison(args.from_comparison.resolve())
    return Replay(read_json(args.request))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--request', type=Path, help='이미 작성한 전처리 특징 요청 JSON')
    group.add_argument('--from-comparison', type=Path, help='기존 v2 비교 결과에서 요청 JSON 생성')
    group.add_argument('--example-cold', action='store_true', help='저장된 최신 v2 춥다 비교로 재현')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--data-root', type=Path, default=KSL_DATA)
    parser.add_argument('--output', type=Path, default=KSL_DATA / 'feature_inference_runs')
    args = parser.parse_args()
    replay = choose_request(args)
    response, output = run(replay, find_model(replay, args.model_dir, args.data_root), args.output)
    print('\n=== 특징 JSON 추론 완료 ===')
    print('단어 후보:', response['candidate']['display_name'])
    print('확률 신뢰도: 제공하지 않음 / 이웃 투표 비율:', response['neighbor_vote_fraction'])
    if replay.comparison:
        print('기존 분리 모델 예측 재현: 통과')
    print('요청·응답 JSON 저장 후 재읽기: 통과')
    print('저장 폴더:', output.resolve())
    print('원시 XYZ 입력이나 실제 앱 서버가 아닙니다. 외부 전송·재학습 없음.')


if __name__ == '__main__':
    main()
