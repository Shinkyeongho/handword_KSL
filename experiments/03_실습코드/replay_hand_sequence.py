"""Replay saved hand coordinates on a blank canvas, without opening a camera."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import DATA, latest
from ksl.review.sequence import load_sequence, replay


def choose_file(file):
    if file:
        return Path(file).resolve()
    files = list((DATA / 'sequences').glob('sequence_*.json'))
    return latest(files) if files else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', help='Optional JSON path; defaults to newest sequence')
    args = parser.parse_args()
    path = choose_file(args.file)
    if path is None:
        print('sequences 폴더에 파일이 없습니다. 먼저 연속 좌표를 기록하세요.')
        return
    try:
        data = load_sequence(path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'파일 읽기 실패: {error}')
        return
    if min(data['image']['width'], data['image']['height']) <= 0:
        print('이미지 크기가 올바르지 않습니다.')
        return
    print(f'재생 파일: {path}')
    print(f"저장된 프레임: {len(data['frames'])} / 손 좌표만 재생하며 사진과 영상은 사용하지 않습니다.")
    print('SPACE: 일시정지/재개 / R: 처음부터 / Q 또는 ESC: 종료')
    print('좌우 표시는 모델의 예측입니다. 실제 좌우 손이 맞는지는 직접 확인해야 합니다.')
    replay(data)


if __name__ == '__main__':
    main()
