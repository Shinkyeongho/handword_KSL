"""검증한 개별 도구를 순서대로 실행하는 재시작 가능한 배치 실행기."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.datasets.mediapipe_batch import Batch, check_tools, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('pilot8', 'all'), default='pilot8', help='기본은 확인한 8개 표본만 실행')
    parser.add_argument('--data-root', type=Path, default=KSL_DATA)
    parser.add_argument('--dry-run', action='store_true', help='파일 변경이나 추론 없이 대상·도구 확인')
    args = parser.parse_args()
    # 단계별 명령은 항상 04_데이터/ksl_data에 저장하므로, 다른 폴더를 받으면 결과가 섞이기 전에 멈춥니다.
    if not args.dry_run and args.data_root.resolve() != KSL_DATA.resolve():
        raise ValueError('실제 실행은 04_데이터/ksl_data를 사용해야 합니다.')
    model_root = check_tools(args.data_root)
    jobs = plan(args.data_root, args.scope)
    print(f'대상: {len(jobs)}개 / 범위: {args.scope}', flush=True)
    if args.dry_run:
        for job in jobs:
            print(job.sequence, job.segment['class_id'])
        print('사전 확인 통과. 모델 실행·파일 생성·학습 없음.')
        return
    results, report = Batch(args.data_root, args.scope, jobs, model_root).run()
    created, reused, failed = (sum(row['status'] == status for row in results)
                               for status in ('created', 'reused', 'failed'))
    print(f'\n=== 배치 결과: 신규 {created} / 재사용 {reused} / 실패 {failed} ===')
    print('결과표:', report.resolve())
    print('모델 학습은 실행하지 않았습니다.')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
