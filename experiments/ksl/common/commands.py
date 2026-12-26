"""다른 파이썬 명령을 자식 프로세스로 실행합니다."""
import os
import subprocess
import sys

ERROR_TEXT_LIMIT = 4000


def utf8_environment(**extra):
    """자식 프로세스의 출력이 UTF-8이 되도록 환경 변수를 준비합니다."""
    return {**os.environ, 'PYTHONIOENCODING': 'utf-8', **extra}


def run_script(script, arguments):
    """스크립트를 실행하고, 실패하면 마지막 출력을 오류로 알립니다."""
    result = subprocess.run([sys.executable, str(script), *map(str, arguments)], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', env=utf8_environment())
    if result.returncode:
        raise RuntimeError((result.stderr + '\n' + result.stdout)[-ERROR_TEXT_LIMIT:])
    return result
