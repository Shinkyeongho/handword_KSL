"""정리한 코드가 정리하기 전 코드(98de988)와 같은 값을 계산하는지 확인합니다."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import golden_inputs as inputs
from support import EXPERIMENTS, GOLDEN, ROOT, golden
from ksl.common.folders import resolve_saved_path
from ksl.events.attempt import validate_attempt
from ksl.events.team import to_attempt, validate_team_batch
from ksl.features.hand_local import transform
from ksl.features.normalize import normalize
from ksl.features.resample import select_frames
from ksl.hands.assignment import assign
from ksl.jobs.requests import request_fingerprint, validate_features
from ksl.models.knn import metrics, predict


class CalculationResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = golden()
        with np.load(GOLDEN / 'features.npz') as saved:
            cls.arrays = {name: saved[name] for name in saved.files}

    def assert_arrays(self, prefix, actual):
        expected = {name[len(prefix):]: value for name, value in self.arrays.items() if name.startswith(prefix)}
        self.assertEqual(set(expected), set(actual))
        for name, value in expected.items():
            with self.subTest(array=prefix + name):
                self.assertEqual(actual[name].dtype, value.dtype)
                np.testing.assert_allclose(actual[name], value, rtol=0, atol=1e-6, equal_nan=True)

    def test_normalize_and_select_frames(self):
        points, valid, visibility = inputs.body_points()
        normalized, error = normalize(points, valid, visibility, inputs.WIDTH, inputs.HEIGHT)
        self.assert_arrays('normalized_', normalized)
        self.assertAlmostEqual(error, float(self.arrays['normalize_error']), places=6)
        selected, rows = select_frames(inputs.with_times(normalized))
        self.assert_arrays('selected_', {**selected, 'rows': rows})

    def test_every_feature_variant(self):
        base = inputs.base_features()
        self.assert_arrays('transform_', {name: transform(base, name) for name in inputs.VARIANTS})

    def test_knn_predictions_and_metrics(self):
        train_x, train_y, query_x, truth = inputs.samples()
        for k, expected in self.results['knn'].items():
            with self.subTest(k=k):
                guesses, votes = predict(train_x, train_y, query_x, int(k), inputs.CLASS_COUNT)
                self.assertEqual(guesses.tolist(), expected['guesses'])
                self.assertEqual(votes.tolist(), expected['votes'])
                self.assertEqual(metrics(truth, guesses, inputs.CLASS_NAMES), expected['metrics'])

    def test_both_hand_assignment_rules(self):
        for version, expected in self.results['assignment'].items():
            with self.subTest(version=version):
                self.assertEqual(assign(inputs.hand_frames(), inputs.HEIGHT / inputs.WIDTH, version), expected)


class SavedFormats(unittest.TestCase):
    """이미 저장된 작업·이벤트·경로를 계속 읽을 수 있는지 봅니다."""

    @classmethod
    def setUpClass(cls):
        cls.results = golden()

    def test_request_fingerprints(self):
        actual = {key: request_fingerprint(value) for key, value in inputs.request_values().items()}
        self.assertEqual(actual, self.results['request_fingerprints'])

    def test_accepted_and_refused_inputs(self):
        cases = (('attempts', validate_attempt, inputs.attempts()), ('team_events', to_attempt, inputs.team_events()),
                 ('team_batches', validate_team_batch, inputs.team_batches()),
                 ('feature_inputs', validate_features, inputs.feature_inputs()))
        for name, check, values in cases:
            self.assertEqual(len(values), len(self.results[name]))
            for number, (value, expected) in enumerate(zip(values, self.results[name])):
                with self.subTest(name=name, number=number):
                    self.assertEqual(inputs.outcome(check, value), expected)

    def test_paths_saved_before_the_folders_moved(self):
        for name, expected in self.results['saved_paths'].items():
            with self.subTest(name=name):
                actual = resolve_saved_path(str(EXPERIMENTS / name / '파일'))
                self.assertEqual(Path(actual).relative_to(EXPERIMENTS).as_posix(), expected)

    def test_paths_outside_the_experiments_stay_the_same(self):
        for value in (str(ROOT / 'docs' / 'models'), 'models/hand.task'):
            self.assertEqual(resolve_saved_path(value), Path(value))


class CommandHelp(unittest.TestCase):
    """명령 이름, 옵션, 설명이 그대로인지 원래 --help 출력과 비교합니다."""

    def test_help_text(self):
        expected = json.loads((GOLDEN / 'help.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            children = {name: subprocess.Popen(
                [sys.executable, '-B', str(ROOT / name), '--help'], cwd=folder, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env={**os.environ, **inputs.HELP_ENVIRONMENT})
                for name, text in expected.items() if text is not None}
            outputs = {name: child.communicate(timeout=120) for name, child in children.items()}
        for name, (output, error) in outputs.items():
            with self.subTest(command=name):
                self.assertEqual(children[name].returncode, 0, error.decode('utf-8', 'replace'))
                # 줄을 바꾸는 위치는 Python 버전마다 달라 글과 순서만 비교합니다.
                self.assertEqual(output.decode('utf-8').split(), expected[name].split())

    def test_no_command_is_missing(self):
        expected = json.loads((GOLDEN / 'help.json').read_text(encoding='utf-8'))
        for name in expected:
            self.assertTrue((ROOT / name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
