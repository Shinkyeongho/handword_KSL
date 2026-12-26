"""Run the existing single-video extractor sequentially; summarize raw coordinates."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.commands import run_script
from ksl.common.files import sha256_file
from ksl.common.folders import CODE, HAND_MODEL, KSL_DATA, POSE_MODEL
from ksl.datasets.ksl_raw import inspect_result, raw_paths
from ksl.datasets.ksl_videos import class_videos, process_videos

EXTRACTOR = CODE / 'extract_one_video.py'
FIELDS = ['video', 'class_id', 'signer_id', 'status', 'frame_count',
          'left_present_pct', 'right_present_pct', 'both_missing_frames',
          'both_missing_pct', 'longest_both_missing_run', 'pose_present_pct',
          'shoulders_visible_pct', 'ambiguous_left_frames', 'ambiguous_right_frames', 'error']


def extract(video, class_id, model_hashes):
    """좌표를 추출하거나 이전 결과를 다시 쓰고, 검출 상태를 요약한 결과표 한 줄을 만듭니다."""
    paths = raw_paths(video, class_id)
    existing = [path.exists() for path in paths]
    if any(existing) and not all(existing):
        raise ValueError('기존 결과가 일부만 있습니다. NPZ/JSON을 확인하세요. 자동 삭제하지 않습니다.')
    if not any(existing):
        run_script(EXTRACTOR, ['--video', video])
    return {**inspect_result(video, *paths, model_hashes), 'status': 'reused' if all(existing) else 'extracted'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', nargs='+', type=int, default=[1, 13])
    args = parser.parse_args()
    if not EXTRACTOR.is_file():
        raise FileNotFoundError(f'먼저 extract_one_video.py를 복사하세요: {EXTRACTOR}')
    model_hashes = {path.name: sha256_file(path) for path in (HAND_MODEL, POSE_MODEL)}
    videos = class_videos(args.classes, '대상 영상이 없습니다')
    report_path = KSL_DATA / 'extraction_report.csv'
    print(f'대상: {len(videos)}개 / CPU 순차 처리 / 기존 좌표를 덮어쓰지 않습니다.', flush=True)
    failed = process_videos(
        videos, lambda video, class_id: extract(video, class_id, model_hashes), report_path, FIELDS,
        order=lambda row: -row.get('both_missing_pct', 0),
        describe=lambda row: f"{row['status']} | {row['frame_count']}프레임 | 양손 미검출 {row['both_missing_pct']}%",
        error='파일명과 분류 폴더를 확인하세요.')
    print(f'검출 상태 표: {report_path}')
    print('표의 미검출률은 검토 우선순위이며, 수어 정확도나 자동 제외 기준이 아닙니다.')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
