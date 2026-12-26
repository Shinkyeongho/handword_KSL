"""커피 영상 업로드·해시·저장본 추론과 실패 응답을 실제 HTTP로 검사합니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.checks.video_upload import UploadCheck
from ksl.common.folders import COFFEE_VIDEO, VIDEO_PIPELINE

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8769)
    parser.add_argument('--video', type=Path, default=COFFEE_VIDEO)
    parser.add_argument('--pipeline-dir', type=Path, default=VIDEO_PIPELINE)
    args = parser.parse_args()
    report, output = UploadCheck(args.port, args.video, args.pipeline_dir, HERE / 'results').run()
    print('\n검사 완료:', report['passed'], '개 PASS')
    print('파일 ID:', report['upload_response']['file_id'])
    print('검사 기록:', output)


if __name__ == '__main__':
    main()
