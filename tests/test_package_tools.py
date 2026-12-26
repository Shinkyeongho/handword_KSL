"""저장소 점검 도구: 링크, 원본 대조, 보고서 계산 표, 그림 만들기."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from support import ROOT
from toolkit.diagrams import event_delivery, learning_events
from toolkit.package.files import check_json, check_python
from toolkit.package.links import check_markdown
from toolkit.package.provenance import check_sources, git_reader
from toolkit.performance.reports import REPORTS, audit_all


class PackageCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding='utf-8')
        return path


class Links(PackageCase):
    def check(self, text):
        self.write('README.md', text)
        return check_markdown(self.root)['local_links']

    def test_files_headings_and_line_numbers(self):
        self.write('docs/안내.md', '# 실행 방법 (로컬)\n')
        self.write('code.py', 'a = 1\nb = 2\n')
        self.assertEqual(self.check('# 제목\n[a](docs/%EC%95%88%EB%82%B4.md#실행-방법-로컬) [b](code.py#L1-L2) [c](code.py#L2) '
                                    '[d](#제목) [e](docs) [f](https://example.com/none) [g](mailto:a@b)\n'), 5)

    def test_broken_links_are_reported(self):
        self.write('code.py', 'a = 1\nb = 2\n')
        for target in ('none.md', 'code.py#L3', 'code.py#L2-L1', 'code.py#L0', 'code.py#main', '#없는-제목'):
            with self.subTest(target=target), self.assertRaisesRegex(AssertionError, 'README.md'):
                self.check(f'# 제목\n[a]({target})\n')

    def test_unclosed_code_block(self):
        with self.assertRaisesRegex(AssertionError, '닫히지'):
            self.check('```\ncode\n')

    def test_syntax_errors_and_skipped_folders(self):
        for folder in ('.git', '.venv', '__pycache__', 'node_modules', 'Pods', 'DerivedData', 'runtime'):
            self.write(f'{folder}/lib.py', 'def broken(')
        self.write('ok.py', 'a = 1')
        self.write('ok.json', {})
        self.assertEqual({**check_python(self.root), **check_json(self.root)}, {'python': 1, 'json': 1})
        self.write('bad.py', 'def broken(')
        with self.assertRaises(SyntaxError):
            check_python(self.root)
        self.write('bad.json', '{')
        with self.assertRaises(ValueError):
            check_json(self.root)


class Sources(PackageCase):
    def setUp(self):
        super().setUp()
        self.originals = {'same.py': b'same', 'changed.py': b'before', 'removed.py': b'gone'}
        self.write('same.py', 'same')
        self.write('changed.py', 'after')
        self.write('new.py', 'new')
        files = [{'destination': name, 'sha256': hashlib.sha256(content).hexdigest()}
                 for name, content in self.originals.items()]
        self.write('evidence/source-inventory.json', {'files': files})
        self.record(('changed.py', ['changed.py', 'new.py']), ('removed.py', ['new.py']))

    def record(self, *changes):
        self.write('evidence/source-changes.json', {'inventory_commit': 'commit', 'files': [
            {'destination': name, 'now': now} for name, now in changes]})

    def check(self, reader=None):
        return check_sources(self.root, lambda root, commit: reader)

    def test_counts(self):
        self.assertEqual(self.check(), {'source_hashes': 1, 'changed_sources': 2, 'originals_in_git': None})
        self.assertEqual(self.check(self.originals.get)['originals_in_git'], 3)

    def test_unrecorded_change_is_reported(self):
        self.record(('removed.py', ['new.py']))
        with self.assertRaisesRegex(AssertionError, 'changed.py.*적혀 있지 않습니다'):
            self.check()

    def test_missing_new_place_is_reported(self):
        self.record(('changed.py', ['changed.py']), ('removed.py', ['none.py']))
        with self.assertRaisesRegex(AssertionError, 'none.py'):
            self.check()

    def test_rewritten_history_is_reported(self):
        with self.assertRaisesRegex(AssertionError, 'git에 남은 원본'):
            self.check(lambda name: b'other')

    def test_copy_without_git_history(self):
        self.assertIsNone(git_reader(self.root, '0' * 40))


class SavedReports(PackageCase):
    def test_every_report_keeps_its_file_hash(self):
        snapshot = {'scope': 's', 'partitions': [{'topic': 't', 'partition': 0, 'kafka_end_offset_exclusive': 3,
                                                  'spark_success_end_offset_exclusive': 1}]}
        path = self.write('offsets.json', snapshot)
        result = audit_all({'offset_snapshot': path})
        self.assertEqual(list(result), ['kind', 'offset_snapshot'])
        self.assertEqual(result['offset_snapshot']['total_offset_lag'], 2)
        self.assertEqual(result['offset_snapshot']['source_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual((result['offset_snapshot']['scope'], result['offset_snapshot']['captured_at']), ('s', None))

    def test_options(self):
        self.assertEqual({report.option: report.argument for report in REPORTS}, {
            '--recovery-report': 'recovery_report', '--job-report': 'job_report',
            '--offset-snapshot': 'offset_snapshot'})


class Diagrams(unittest.TestCase):
    def test_saved_pictures_match_the_code(self):
        for name, draw in (('app-learning-events.svg', learning_events.draw),
                           ('app-event-delivery.svg', event_delivery.draw)):
            with self.subTest(name=name):
                saved = (ROOT / 'assets/diagrams' / name).read_text(encoding='utf-8')
                self.assertEqual(draw(), saved)


if __name__ == '__main__':
    unittest.main()
