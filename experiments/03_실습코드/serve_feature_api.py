"""노트북 내부에서만 실행하는 전처리 특징 추론 HTTP API 시제품."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.common.folders import KSL_DATA
from ksl.serving.feature_api import create_app, find_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError('포트 번호는1~65535 범위여야 합니다.')
    model_dir = args.model_dir or find_model(KSL_DATA)
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError('가상환경에 fastapi와 uvicorn을 먼저 설치하세요.') from error
    app = create_app(model_dir)
    print('사용 모델:', model_dir.resolve())
    print(f'상태 확인: http://127.0.0.1:{args.port}/health')
    print(f'실험 API 문서: http://127.0.0.1:{args.port}/docs')
    print('이 터미널은 서버용으로 유지하세요. 종료: Ctrl+C', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
