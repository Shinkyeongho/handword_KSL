"""제공받은 원본과 저장소 파일을 대조합니다.

evidence/source-inventory.json은 2026-11-26에 받은 원본의 해시입니다. 그 뒤에 바뀐 파일은
evidence/source-changes.json에 이유와 함께 적습니다. 적지 않은 파일이 바뀌면 오류로 알립니다.
"""
import hashlib
import json
import subprocess


def _load(root, name):
    return json.loads((root / 'evidence' / name).read_text(encoding='utf-8-sig'))


def git_reader(root, commit):
    """그 커밋의 파일 내용을 읽는 함수입니다. git 기록이 없는 사본이면 None입니다."""
    def git(*words):
        return subprocess.run(['git', *words], cwd=root, capture_output=True)
    try:
        if git('cat-file', '-e', f'{commit}^{{commit}}').returncode:
            return None
    except FileNotFoundError:
        return None
    return lambda name: git('show', f'{commit}:{name}').stdout


def _matches(content, digest):
    return hashlib.sha256(content).hexdigest() == digest


def _check_changed(root, name, change):
    if change is None:
        raise AssertionError(f'{root / name}: 원본과 다르지만 source-changes.json에 적혀 있지 않습니다.')
    for now in change['now']:
        if not (root / now).exists():
            raise AssertionError(f'{name}: 옮긴 곳으로 적은 파일이 없습니다: {now}')


def check_sources(root, reader=git_reader):
    """원본 그대로인 파일, 바뀐 파일, git 기록에서 원본을 다시 확인한 파일의 수입니다."""
    changes = _load(root, 'source-changes.json')
    changed = {item['destination']: item for item in changes['files']}
    read_original = reader(root, changes['inventory_commit'])
    counts = {'source_hashes': 0, 'changed_sources': 0, 'originals_in_git': 0 if read_original else None}
    for source in _load(root, 'source-inventory.json')['files']:
        name, digest = source['destination'], source['sha256']
        path = root / name
        if path.is_file() and _matches(path.read_bytes(), digest):
            counts['source_hashes'] += 1
        else:
            _check_changed(root, name, changed.get(name))
            counts['changed_sources'] += 1
        if read_original:
            if not _matches(read_original(name), digest):
                raise AssertionError(f'{name}: git에 남은 원본의 해시가 다릅니다.')
            counts['originals_in_git'] += 1
    return counts
