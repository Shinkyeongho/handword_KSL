"""Inspect KSL ZIP and safely export selected classes without pickle.load."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.datasets.ksl_subset import Selection, export_subset, read_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=KSL_DATA)
    parser.add_argument('--classes', type=int, nargs='+', default=[1, 13])
    parser.add_argument('--max-per-class', type=int, default=0, help='0 exports all selected videos')
    args = parser.parse_args()
    if args.max_per_class < 0:
        parser.error('--max-per-class must be nonnegative')
    root = args.output.resolve()
    labels, label_hash = read_labels(args.labels)
    chosen = list(dict.fromkeys(args.classes))
    for class_id in chosen:
        if not labels.get(class_id):
            parser.error(f'{class_id}: 비어 있거나 없는 라벨입니다.')
    report = export_subset(args.zip, labels, label_hash, Selection(chosen, args.max_per_class), root)
    print(f"원본 영상: {report['video_count']}개 / 영상이 있는 클래스: {report['class_count_with_videos']}개")
    for class_id in chosen:
        item = report['selected_classes'][str(class_id)]
        print(f"{class_id:02d}: {item['label']} / {item['exported']}개 추출")
    print(f'저장 위치: {root}')
    print('manifest.csv: 원본 번호와 라벨 연결 / class_labels.json: 안전하게 변환한 라벨')
    print('파일명 앞 번호가 촬영자 번호인지는 미확인입니다. 실제 영상과 출처 설명으로 확인하세요.')


if __name__ == '__main__':
    main()
