"""Batch raw hand preservation + experimental Pose assignment, not training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.commands import run_script
from ksl.common.files import read_json
from ksl.common.folders import CODE, KSL_DATA
from ksl.datasets.ksl_raw import raw_paths
from ksl.datasets.ksl_videos import class_videos, process_videos
from ksl.hands.pose_matching import result_paths, validate_existing

SCRIPTS = ('review_raw_hands.py', 'assign_hands_experiment.py')
FIELDS = ['class_id', 'signer_id', 'video', 'status', 'frame_count',
          'before_both_missing', 'after_both_missing', 'recovered_frames_net',
          'before_left_present', 'after_left_present', 'before_right_present', 'after_right_present',
          'raw_zero_detection_frames', 'raw_duplicate_label_frames', 'error']


def experiment(video, class_id):
    """원시 손 검출과 손 배정을 실행하거나 다시 쓰고, 배정 전후를 비교한 결과표 한 줄을 만듭니다."""
    source, metadata = raw_paths(video, class_id)
    if not source.is_file() or not metadata.is_file():
        raise FileNotFoundError('기존 좌표 또는 메타데이터가 없습니다.')
    run_script(CODE / SCRIPTS[0], ['--video', video, '--no-preview'])
    raw_path = KSL_DATA / 'raw_hand_diagnostics' / f'{class_id:02d}' / f'{video.stem}.json'
    expected = result_paths(source, class_id)
    reused = all(path.is_file() for path in expected)
    if not reused:
        if any(path.exists() for path in expected):
            raise ValueError('실험 결과 일부만 있습니다. 파일을 확인하세요. 자동 삭제하지 않습니다.')
        run_script(CODE / SCRIPTS[1], ['--raw', raw_path, '--coordinates', source])
    count, before, after = validate_existing(expected[0], raw_path, source)
    summary = read_json(raw_path)['summary']
    return {'status': 'reused' if reused else 'created', 'frame_count': count,
            'before_both_missing': before['both_missing_frames'], 'after_both_missing': after['both_missing_frames'],
            'recovered_frames_net': before['both_missing_frames'] - after['both_missing_frames'],
            'before_left_present': before['left_present_frames'], 'after_left_present': after['left_present_frames'],
            'before_right_present': before['right_present_frames'],
            'after_right_present': after['right_present_frames'],
            'raw_zero_detection_frames': summary['raw_zero_detection_frames'],
            'raw_duplicate_label_frames': summary['duplicate_label_frames']}


def describe(row):
    return (f"{row['status']} | 양손 좌표 없음 {row['before_both_missing']} -> {row['after_both_missing']} "
            f"| 순감소 {row['recovered_frames_net']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', type=int, nargs='+', default=[1, 13])
    args = parser.parse_args()
    for name in SCRIPTS:
        if not (CODE / name).is_file():
            raise FileNotFoundError(f'필요한 스크립트가 없습니다: {name}')
    videos = class_videos(args.classes, '영상이 없습니다')
    report = KSL_DATA / 'assignment_comparison.csv'
    print(f'대상 {len(videos)}개 / 실험 결과 별도 저장 / 학습 실행 안 함', flush=True)
    # 결과가 나빠진 영상(순감소가 음수)이 성공한 영상 중 가장 위에 오도록 정렬합니다.
    failed = process_videos(videos, experiment, report, FIELDS, lambda row: row.get('recovered_frames_net', 0),
                            describe, '파일명과 분류 폴더가 일치하지 않습니다.')
    print(f'비교표: {report}')
    print('recovered_frames_net은 양손 좌표 없음의 순감소입니다. 양손 복구 수나 인식 정확도가 아닙니다.')
    print('미검증 실험: 자동 학습 포함/제외 판정은 하지 않습니다.')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
