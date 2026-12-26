"""코드 구조의 약속을 지키는지 확인합니다. 규칙은 docs/refactoring.md에 있습니다."""
import ast
import unittest

from support import EXPERIMENTS, ROOT

PACKAGE = EXPERIMENTS / 'ksl'
COMMAND_FOLDERS = ('02_파이프라인', '03_실습코드', 'team-event-validation')
HEAVY = {'cv2', 'mediapipe', 'pymongo', 'kafka', 'pyspark', 'fastapi', 'starlette', 'uvicorn', 'numpy'}
MAX_COLUMNS, MAX_FUNCTION_LINES = 120, 42


def sources():
    folders = [PACKAGE, *(EXPERIMENTS / name for name in COMMAND_FOLDERS), ROOT / 'tools', ROOT / 'tests']
    for folder in folders:
        for path in sorted(folder.rglob('*.py')):
            yield path, path.read_text(encoding='utf-8')


def commands():
    return [path for name in COMMAND_FOLDERS for path in sorted((EXPERIMENTS / name).rglob('*.py'))]


def imported(nodes):
    """import한 모듈의 전체 이름입니다."""
    for node in nodes:
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield '.' * node.level + (node.module or '')


class Structure(unittest.TestCase):
    def test_line_and_function_length(self):
        for path, text in sources():
            for number, line in enumerate(text.splitlines(), 1):
                self.assertLessEqual(len(line), MAX_COLUMNS, f'{path}:{number}')
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertLessEqual(node.end_lineno - node.lineno + 1, MAX_FUNCTION_LINES, f'{path} {node.name}')

    def test_package_modules_and_functions_are_described(self):
        for path in PACKAGE.rglob('*.py'):
            self.assertTrue(ast.get_docstring(ast.parse(path.read_text(encoding='utf-8'))), path)

    def test_heavy_libraries_are_loaded_only_when_used(self):
        """옵션 확인이나 가벼운 시험에 카메라, Spark, 서버 라이브러리가 필요하지 않게 합니다."""
        for path in PACKAGE.rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            loaded = {name.split('.')[0] for name in imported(tree.body)}
            self.assertFalse(loaded & HEAVY, path)

    def test_commands_only_use_the_package(self):
        """명령 파일끼리는 서로 불러 쓰지 않습니다. 사본이 다시 생기는 것을 막습니다."""
        names = {path.stem for path in commands()}
        for path in commands():
            tree = ast.parse(path.read_text(encoding='utf-8'))
            self.assertFalse({name.split('.')[0] for name in imported(ast.walk(tree))} & names, path)
            self.assertIn('ksl', {name.split('.')[0] for name in imported(tree.body)}, path)

    def test_package_does_not_import_commands(self):
        names = {path.stem for path in commands()}
        for path in PACKAGE.rglob('*.py'):
            found = {name.split('.')[0] for name in imported(ast.walk(ast.parse(path.read_text(encoding='utf-8'))))}
            self.assertFalse(found & names, path)


if __name__ == '__main__':
    unittest.main()
