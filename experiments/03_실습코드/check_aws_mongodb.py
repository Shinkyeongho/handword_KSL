"""SSH 터널을 통해 AWS 시안 DB의 인증 및 제한된 CRUD를 확인한다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ksl.checks.aws_mongodb import check_aws_mongodb


def main():
    try:
        from pymongo import MongoClient
    except ImportError:
        print('pymongo가 없습니다. 프로젝트 가상환경의 Python으로 실행하세요.')
        return 1
    passed, path = check_aws_mongodb(MongoClient)
    print(f"\n검사 결과: {'PASS' if passed else 'FAIL'}")
    print(f'검사 기록: {path}')
    print('비밀번호 저장 없음 / 기존 업무 문서 수정·삭제 없음')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
