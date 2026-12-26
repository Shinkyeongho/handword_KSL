"""영상 업로드·파일 저장만 검증하는 로컬 API. 인식 작업은 아직 접수하지 않습니다."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ksl.serving.upload_api import create_app
from ksl.uploads.store import MIB, UploadLimits, VideoStore

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8769)
    parser.add_argument('--storage', type=Path, default=HERE / 'storage')
    parser.add_argument('--max-file-mib', type=int, default=50)
    parser.add_argument('--max-seconds', type=float, default=10)
    parser.add_argument('--max-side', type=int, default=1920)
    args = parser.parse_args()
    if min(args.max_file_mib, args.max_seconds, args.max_side) <= 0:
        raise ValueError('제한 값은 양수여야 합니다.')
    store = VideoStore(args.storage, UploadLimits(args.max_file_mib * MIB, args.max_seconds, args.max_side))
    import uvicorn
    print(f'영상 업로드 API: http://127.0.0.1:{args.port}', flush=True)
    print('저장 위치:', store.root, flush=True)
    print('파일 저장 전용입니다. 인식·Kafka 작업 접수 전 / 종료 Ctrl+C', flush=True)
    uvicorn.run(create_app(store), host='127.0.0.1', port=args.port, limit_concurrency=8, timeout_keep_alive=5)


if __name__ == '__main__':
    main()
