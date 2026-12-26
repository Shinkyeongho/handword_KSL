"""Display saved MediaPipe177 coordinates on the original video; no inference."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.files import sha256_file
from ksl.common.folders import KSL_DATA, latest, resolve_saved_path
from ksl.review.coordinates import AssignedCoordinatesView, load_assigned
from ksl.review.player import play
from ksl.vision.video import opened, video_info


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path)
    parser.add_argument('--start', type=int, help='원본 영상 프레임 번호, 1부터 시작')
    args = parser.parse_args()
    path = (args.coordinates or latest((KSL_DATA / 'mediapipe177_pilot').rglob('NIA_SL_WORD0815_REAL12_F.npz'),
                                       '먼저 우유 영상의 177개 좌표를 생성하세요.')).resolve()
    meta, data = load_assigned(path)
    video = resolve_saved_path(meta['source_video'])
    if sha256_file(video) != meta['video_sha256']:
        raise ValueError('원본 영상이 변경됐습니다.')
    word = np.flatnonzero(data['word_interval_mask'])
    if not len(word):
        raise ValueError('단어 구간이 비어 있습니다.')
    start = args.start - 1 if args.start is not None else int(word[0])
    if not 0 <= start < len(data['coordinates']):
        raise ValueError('시작 프레임 번호 범위를 확인하세요.')
    print('좌표:', path)
    print(f'라벨 기준 동작 구간: {word[0] + 1}~{word[-1] + 1}번')
    print('상체 초록색 / 왼손 청록색 / 오른손 주황색. 좌우 이름은 모델 기반 후보입니다.')
    with opened(video, '원본 영상 열기 실패') as capture:
        if abs(video_info(capture).fps - meta['fps']) > 1e-5:
            raise ValueError('영상 FPS가 다릅니다.')
        play(capture, AssignedCoordinatesView(data, meta['fps'], int(word[0])), start)


if __name__ == '__main__':
    main()
