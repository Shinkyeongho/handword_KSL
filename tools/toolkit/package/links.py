"""Markdown 문서의 코드 묶음 표시와, 저장소 안을 가리키는 링크를 확인합니다."""
import re
from urllib.parse import unquote

from .files import packaged_files

LINK = re.compile(r'\[[^\]]+\]\(([^)]+)\)')
HEADING = re.compile(r'^#{1,6}\s+(.+)$', re.M)
LINES = re.compile(r'L(\d+)(?:-L(\d+))?')


def _read(path):
    return path.read_text(encoding='utf-8-sig')


def _heading_anchors(text):
    return [re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-') for heading in HEADING.findall(text)]


def _anchor_exists(path, anchor):
    """문서는 제목을, 코드는 줄 번호(#L12-L30)를 봅니다."""
    text = _read(path)
    lines = LINES.fullmatch(anchor)
    if path.suffix == '.md' or not lines:
        return anchor in _heading_anchors(text)
    first, last = int(lines[1]), int(lines[2] or lines[1])
    return 1 <= first <= last <= len(text.splitlines())


def _is_external(target):
    return '://' in target or target.startswith('mailto:')


def _check_link(path, target):
    name, _, anchor = target.partition('#')
    destination = path.parent / unquote(name) if name else path
    if not destination.exists():
        raise AssertionError(f'{path}: 링크한 파일이 없습니다: {target}')
    if anchor and destination.is_file() and not _anchor_exists(destination, anchor):
        raise AssertionError(f'{path}: 링크한 제목이나 줄이 없습니다: {target}')


def check_markdown(root):
    paths, links = packaged_files(root, '.md'), 0
    for path in paths:
        text = _read(path)
        if len(re.findall(r'^```', text, re.M)) % 2:
            raise AssertionError(f'{path}: 코드 묶음이 닫히지 않았습니다.')
        for target in LINK.findall(text):
            if not _is_external(target):
                _check_link(path, target)
                links += 1
    return {'markdown': len(paths), 'local_links': links}
