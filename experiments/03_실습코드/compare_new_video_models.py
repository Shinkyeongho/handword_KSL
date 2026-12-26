"""같은 영상의 좌표로 기존 모델과 손 모양·위치 분리 모델을 비교."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA, RECORDINGS, latest, latest_recording
from ksl.predictions.comparison import Interval, ModelPair, compare, predict_in_child
from ksl.vocabulary import DISPLAY_NAMES, display_name


def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--video', type=Path)
    group.add_argument('--latest-recording', action='store_true', help='recordings 폴더의 가장 최근 MP4 사용')
    group.add_argument('--report', type=Path, help='이미 추출한 prediction.json 재사용')
    group.add_argument('--selection', type=Path, help='화면에서 저장한 동작 구간 JSON')
    group.add_argument('--latest-selection', action='store_true', help='가장 최근 저장한 동작 구간 사용')
    parser.add_argument('--model-dir', type=Path, help='생략 시 최신 비교 실험의 손 위치 추가 모델')
    parser.add_argument('--truth', choices=tuple(DISPLAY_NAMES))
    parser.add_argument('--data-root', type=Path, default=KSL_DATA)
    parser.add_argument('--output', type=Path, help='비교 기록 저장 폴더. 생략하면 원래 예측 기록 옆에 저장')
    parser.add_argument('--start-frame', type=int, help='실제 동작 시작 프레임, 1부터 시작')
    parser.add_argument('--end-frame', type=int, help='실제 동작 끝 프레임, 해당 프레임 포함')
    parser.add_argument('--assignment-v2', action='store_true', help='학습·예측 모두 새 한 손 배정 규칙의 별도 모델 사용')
    args = parser.parse_args()
    if (args.start_frame is None) != (args.end_frame is None):
        raise ValueError('시작과 끝 프레임을 함께 지정하세요.')
    if args.report and args.start_frame is not None:
        raise ValueError('새 구간을 적용하려면 --report 대신 --video 또는 --latest-recording을 사용하세요.')
    if (args.selection or args.latest_selection) and args.start_frame is not None:
        raise ValueError('저장 구간과 직접 프레임 지정을 동시에 사용할 수 없습니다.')
    return args


def choose_interval(args):
    if args.selection:
        return Interval.from_selection(args.selection.resolve())
    if args.latest_selection:
        paths = (args.data_root / 'gesture_selections').glob('*.selection.json')
        return Interval.from_selection(latest(paths, '먼저 화면에서 동작 구간을 저장하세요.').resolve())
    return Interval(args.start_frame, args.end_frame)


def choose_video(args, interval):
    if args.data_root.resolve() != KSL_DATA.resolve():
        raise ValueError('영상 추출은 04_데이터/ksl_data를 사용해야 합니다.')
    if interval.selection:
        video = interval.selected_video()
    elif args.latest_recording:
        video = latest_recording(RECORDINGS, '먼저 웹캠 촬영 프로그램으로 새 영상을 저장하세요.').resolve()
    else:
        video = args.video.resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    return video


def extract_report(args, models, interval):
    """영상에서 좌표를 뽑아 예측한 기록을 새로 만듭니다."""
    video = choose_video(args, interval)
    print('비교할 영상:', video, flush=True)
    model = ['--model-dir', str(models.original)] if args.assignment_v2 else []
    return predict_in_child(video, model + interval.arguments(video))


def print_record(record, output):
    v2 = record['hand_assignment_version'] == 'v2'
    original, experimental, quality = record['original'], record['experimental'], record['quality']
    frames = record['selected_source_frames_1based']
    print('\n=== 같은 영상의 두 모델 비교 ===')
    print('손 배정 버전:', 'v2 (새 규칙의 두 모델)' if v2 else 'v1 (기존 규칙)')
    truth = record['actual_class_user_supplied']
    print('실제 단어:', display_name(truth) if truth else '미입력')
    print(f'입력 구간: 원본 {frames[0]}~{frames[-1]}번 / 구간 내 원본 {quality["interval_frames"]}프레임 → 선택 30프레임')
    print('기본 XY 모델:' if v2 else '기존 모델:', display_name(original['candidate']), f'(k={original["k"]})')
    print('손 모양·위치 분리 모델:', display_name(experimental['candidate']), f'(k={experimental["k"]})')
    print('정규화 가능 프레임:', quality['normalizable_selected_frames'], '/30')
    print('손 누락: 왼손', quality['left_hand_unavailable'], '/ 오른손', quality['right_hand_unavailable'])
    if record['known_feature_design_probe']:
        print('주의: 특징 설계에 이미 사용한 영상입니다. 독립 검증으로 세지 않습니다.')
    print('기타 동작 거부 기능 없음. 재학습과 기존 모델 변경 없음.')
    print('비교 기록:', output)


def main():
    args = read_arguments()
    interval = choose_interval(args)
    models = ModelPair(args.data_root, 'v2' if args.assignment_v2 else 'v1', args.model_dir)
    report_path = args.report.resolve() if args.report else extract_report(args, models, interval)
    print_record(*compare(models, report_path, interval, args.truth, args.output))


if __name__ == '__main__':
    main()
