"""새 단일 동작 영상으로 저장된 MediaPipe XY kNN 모델의 단어 후보 확인."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.predictions.video import VideoWordPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=KSL_DATA / 'mediapipe_knn_v1')
    parser.add_argument('--start-seconds', type=float, default=0.0)
    parser.add_argument('--end-seconds', type=float, help='생략하면 영상 끝까지 사용')
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        raise FileNotFoundError(f'새 영상 경로를 확인하세요: {video}')
    report, path = VideoWordPredictor(args.model_dir).predict(video, args.start_seconds, args.end_seconds)
    quality = report['quality']
    print('\n=== 새 영상 예측 결과 ===')
    print('손 배정 버전:', report['hand_assignment_version'])
    print('단어 후보:', report['candidate_display'])
    print('정규화 가능 선택 프레임:', quality['normalizable_selected_frames'], '/30')
    print('손 누락 선택 프레임: 왼손', quality['left_hand_unavailable'], '/ 오른손', quality['right_hand_unavailable'])
    print('기타 동작 거부 기능은 없습니다. 후보를 정답으로 보장하지 않습니다.')
    print('결과:', path)


if __name__ == '__main__':
    main()
