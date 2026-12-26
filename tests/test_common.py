"""여러 역할이 함께 쓰는 파일·배열 처리의 시험입니다."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import support  # noqa: F401

from ksl.common.files import (HASH_BLOCK_BYTES, create_json, fingerprint, read_json, read_rows, sha256_file,
                              write_json, write_rows)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'file'

    def test_hash_of_a_file_longer_than_one_block(self):
        content = b'a' * HASH_BLOCK_BYTES + b'b'
        self.path.write_bytes(content)
        self.assertEqual(sha256_file(self.path), hashlib.sha256(content).hexdigest())

    def test_new_file_never_replaces_an_old_one(self):
        create_json(self.path, {'단어': '커피'}, '다시 읽기 실패')
        with self.assertRaises(FileExistsError):
            create_json(self.path, {})
        self.assertEqual(read_json(self.path), {'단어': '커피'})

    def test_nan_is_refused_unless_allowed(self):
        with self.assertRaises(ValueError):
            write_json(self.path, float('nan'))
        write_json(self.path, float('nan'), allow_nan=True)

    def test_table_opens_in_excel(self):
        """엑셀이 한글을 알아보도록 앞에 BOM을 붙이고, 읽을 때는 뺍니다."""
        rows = [{'단어': '커피', '수': '3'}, {'단어': '우유', '수': '4'}]
        write_rows(self.path, rows)
        self.assertTrue(self.path.read_bytes().startswith(b'\xef\xbb\xbf'))
        self.assertEqual(read_rows(self.path), rows)

    def test_fingerprint_ignores_key_order(self):
        self.assertEqual(fingerprint({'a': 1, 'b': 2}), fingerprint({'b': 2, 'a': 1}))
        self.assertNotEqual(fingerprint({'a': 1}), fingerprint({'a': '1'}))


if __name__ == '__main__':
    unittest.main()
