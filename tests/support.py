"""여러 시험이 함께 쓰는 경로와 준비 작업입니다."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'experiments'
GOLDEN = ROOT / 'tests' / 'golden'
for folder in (EXPERIMENTS, ROOT / 'tools', ROOT / 'tests'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def golden():
    """정리하기 전 코드로 미리 계산해 둔 결과입니다."""
    return json.loads((GOLDEN / 'results.json').read_text(encoding='utf-8'))


def needs(*packages):
    """필요한 라이브러리가 없으면 그 시험을 건너뜁니다."""
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    return unittest.skipIf(missing, f'설치되지 않은 라이브러리: {", ".join(missing)}')
