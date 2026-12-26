"""점검할 파일을 고르고, Python과 JSON의 문법을 확인합니다."""
import json

SKIPPED_FOLDERS = {'.git', '.venv', '__pycache__', 'node_modules', 'Pods', 'DerivedData', 'runtime'}


def packaged_files(root, suffix):
    """내려받은 라이브러리와 실행 중에 생긴 폴더는 뺍니다."""
    return [path for path in sorted(root.rglob(f'*{suffix}'))
            if path.is_file() and not set(path.relative_to(root).parts) & SKIPPED_FOLDERS]


def check_python(root):
    paths = packaged_files(root, '.py')
    for path in paths:
        compile(path.read_bytes(), str(path), 'exec')
    return {'python': len(paths)}


def check_json(root):
    paths = packaged_files(root, '.json')
    for path in paths:
        json.loads(path.read_text(encoding='utf-8-sig'))
    return {'json': len(paths)}
