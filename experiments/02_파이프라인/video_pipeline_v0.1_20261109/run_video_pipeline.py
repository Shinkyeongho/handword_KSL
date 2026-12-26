"""고정된 모델로 영상 파일을 처리합니다. 커피 기준 검사 또는 다른 영상 실행."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_reference import COFFEE_LAST_FRAME, coffee_reference, save_error, verify
from ksl.common.files import sha256_file
from ksl.common.folders import stamp
from ksl.predictions.pipeline import VideoFeaturePipeline

HERE = Path(__file__).resolve().parent
COFFEE_DETAILS = {'reference': '2026-11-05 커피 전체 구간 재사용', 'independent_accuracy_evaluation': False}


def checked_reference(args):
    """--check-coffee일 때 기준 영상과 구간이 맞는지 확인합니다."""
    reference = coffee_reference(HERE / 'reference')
    if sha256_file(args.video) != reference.baseline['video_sha256']:
        raise ValueError('선택한 커피 기준 영상의 해시가 다릅니다.')
    if args.start_frame != 1 or args.end_frame not in (None, COFFEE_LAST_FRAME):
        raise ValueError('커피 기준 검사는 전체 1~91프레임을 사용합니다.')
    return reference


def print_result(report):
    quality = report['quality']
    print('\n=== 서버 영상 처리 완료 ===')
    print('단어 후보:', report['candidate']['display_name'])
    print('선택 구간:', report['frame_interval_1based_inclusive'])
    print('기본 특징:', report['base_shape'], '/ 모델 특징:', report['model_shape'])
    print('손 좌표 불완전 선택 프레임: 왼손', quality['left_hand_unavailable'], '/ 오른손', quality['right_hand_unavailable'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--check-coffee', action='store_true')
    parser.add_argument('--start-frame', type=int, default=1)
    parser.add_argument('--end-frame', type=int)
    args = parser.parse_args()
    output = HERE / 'results' / stamp()
    output.parent.mkdir(exist_ok=True)
    reference = checked_reference(args) if args.check_coffee else None
    try:
        pipeline = VideoFeaturePipeline(HERE / 'model', HERE / 'models')
        report = pipeline.process(args.video, output, args.start_frame, args.end_frame)
        print_result(report)
        if reference and not verify(report, output, reference, COFFEE_DETAILS):
            raise RuntimeError('기준 결과와 차이가 있습니다. 모델을 바꾸지 말고 verification.json을 확인하세요.')
    except Exception as error:
        scope = '영상 처리 재현 검사 실패. 원본 영상·기존 모델 변경 없음.'
        print('실패 기록:', save_error(output, error, scope=scope))
        raise
    print('처리 기록:', output / 'report.json')
    print('특징 요청:', output / 'request.json')
    print('모델 응답:', output / 'response.json')
    print('검증 폴더:', output)
    print('로컬 영상 처리 단계이며 업로드 API·Kafka 연결은 다음 단계입니다.')


if __name__ == '__main__':
    main()
