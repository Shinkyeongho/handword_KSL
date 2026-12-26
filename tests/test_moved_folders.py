"""데이터 폴더를 04_데이터 아래로 옮기기 전에 저장한 경로를, 옮긴 뒤에도 읽는지 확인하는 시험입니다."""
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import support
import numpy as np

from ksl.common import folders
from ksl.common.files import sha256_file, write_json
from ksl.datasets import input_audit
from ksl.datasets.assignment_v2 import StoredStages
from ksl.hands import tracking
from ksl.review import hands


class Opened(Exception):
    """영상을 열려고 한 경로만 확인하고 멈춥니다."""


def stop(path, *_):
    raise Opened(Path(path))


class MovedFolders(unittest.TestCase):
    """파일은 새 위치에 있고, 기록에는 옮기기 전 경로가 적혀 있습니다."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.before = Path(folder.name).resolve()
        self.now = self.before / '04_데이터'
        (self.now / 'ksl_data/raw_hand_diagnostics').mkdir(parents=True)
        (self.now / 'recordings').mkdir()
        self.old_video, self.video = (base / 'recordings/webcam.mp4' for base in (self.before, self.now))
        self.video.write_bytes(b'video')
        self.replace(folders, EXPERIMENTS=self.before,
                     NEW_PARENTS=dict.fromkeys(('ksl_data', 'recordings'), self.now))

    def replace(self, target, **values):
        patch = mock.patch.multiple(target, **values)
        patch.start()
        self.addCleanup(patch.stop)

    def opens_moved_video(self, action, *arguments):
        with self.assertRaises(Opened) as caught:
            action(*arguments)
        self.assertEqual(caught.exception.args[0], self.video)

    def save_stage(self, name, **meta):
        """배열 파일과 설명을 저장하고, 다음 단계가 적어 둘 옮기기 전 경로와 해시를 돌려줍니다."""
        path = self.now / 'ksl_data' / f'{name}.npz'
        np.savez(path, value=[1])
        write_json(path.with_suffix('.json'), meta)
        return (str(self.before / 'ksl_data' / path.name), sha256_file(path), sha256_file(path.with_suffix('.json')))

    def test_new_training_data_from_saved_stages(self):
        raw = self.now / 'ksl_data/raw_hand_diagnostics/word.json'
        write_json(raw, {'video_sha256': 'same', 'frames': []})
        saved_raw = str(self.before / 'ksl_data/raw_hand_diagnostics/word.json')
        path, content, description = self.save_stage('combined', video_sha256='same',
                                                     inputs_sha256={saved_raw: sha256_file(raw)})
        path, content, description = self.save_stage(
            'normalized', source_coordinates=path, source_sha256=content, source_metadata_sha256=description,
            video_width=640, video_height=480)
        path, content, _ = self.save_stage(
            'final', source_normalized=path, source_sha256=content, source_metadata_sha256=description)
        stages = StoredStages({'source_npz': path, 'source_sha256': content})
        self.assertEqual(stages.raw_path, raw)
        self.assertEqual(stages.combined, self.now / 'ksl_data/combined.npz')

    def test_hand_tracking_pilot(self):
        raw = self.now / 'ksl_data/raw_hand_diagnostics/word.json'
        write_json(raw, {'schema_version': tracking.RAW_HANDS_SCHEMA, 'frames': [],
                         'source_video': str(self.old_video)})
        self.replace(tracking, _aspect=stop)
        self.opens_moved_video(tracking.run_pilot, raw)

    def test_hand_assignment_window(self):
        self.replace(hands, opened=stop)
        self.opens_moved_video(hands.review_assignments, {'source_video': str(self.old_video)}, [], 1)

    def test_model_input_window(self):
        self.replace(input_audit, opened=stop)
        self.opens_moved_video(input_audit.review_input, SimpleNamespace(meta={'source_video': str(self.old_video)}))

    def test_new_prediction_window(self):
        video_hash = sha256_file(self.video)
        report = self.now / 'prediction.json'
        write_json(report, {'video': str(self.old_video), 'video_sha256': video_hash})
        write_json(self.now / 'raw_hands.json', {'video_sha256': video_hash, 'fps': 30, 'frames': [],
                                                 'summary': {'frame_count': 0}})
        self.replace(hands, review_raw_hands=stop)
        self.replace(support.sys, argv=['review_new_prediction.py', '--report', str(report)])
        command = folders.CODE / 'review_new_prediction.py'
        with mock.patch('builtins.print'):
            self.opens_moved_video(lambda: runpy.run_path(str(command), run_name='__main__'))


if __name__ == '__main__':
    unittest.main()
