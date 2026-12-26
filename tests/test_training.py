"""학습에서 예측까지: 분할 검사, 모델 저장, 모델을 만든 코드 확인, 요청 하나의 예측."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import golden_inputs as inputs
import support  # noqa: F401  experiments 폴더를 import 경로에 넣습니다.
from ksl.common.arrays import load_arrays
from ksl.common.files import read_json, sha256_file
from ksl.models import code_identity
from ksl.models.knn import KnnModel, choose_k
from ksl.models.predictor import SignFeaturePredictor, feature_request
from ksl.models.training import TrainingData, train
from ksl.models.variants import compare_variants
from ksl.models.versions import BASE_V1, BASE_V2, LOCAL_VARIANT
from ksl.vocabulary import CLASSES, SPLITS, display_name, split_for

GROUPS = {'train': (1, 2, 3), 'validation': (11,), 'test': (13, 14)}


def dataset():
    """단어마다 촬영 코드별 표본 하나씩입니다. 단어가 다르면 좌표도 뚜렷이 다릅니다."""
    random = np.random.default_rng(7)
    rows = [(split, code, label) for split in SPLITS for code in GROUPS[split] for label in range(len(CLASSES))]
    x = np.ones((len(rows), 30, 177), dtype=np.float32)
    for number, (_, _, label) in enumerate(rows):
        x[number, :, :118] = random.normal(0, .01, (30, 118)) + np.linspace(0, label, 118)
    return {'X': x, 'y': np.array([row[2] for row in rows]), 'split': np.array([row[0] for row in rows]),
            'subject_group': np.array([f'REAL{row[1]:02}' for row in rows]),
            'sequence_id': np.array([f'sequence-{number}' for number in range(len(rows))])}


class FolderCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, data, version=BASE_V1, **spec):
        target = self.folder / f'data-{len(list(self.folder.iterdir()))}'
        target.mkdir()
        np.savez_compressed(target / 'dataset.npz', **data)
        text = json.dumps({'preprocessing_version': version, 'class_names': CLASSES, **spec})
        (target / 'preprocessing.json').write_text(text, encoding='utf-8')
        return target


class Splits(FolderCase):
    def refused(self, reason, data=None, **spec):
        with self.assertRaisesRegex(ValueError, reason):
            TrainingData(self.write(data or dataset(), **spec))

    def test_same_person_may_not_be_in_two_splits(self):
        data = dataset()
        data['subject_group'][data['split'] == 'test'] = 'REAL01'
        self.refused('중복', data)

    def test_every_split_needs_every_word(self):
        data = dataset()
        data['y'][(data['split'] == 'validation') & (data['y'] == 3)] = 2
        self.refused('validation에 모든 클래스가', data)

    def test_wrong_arrays_and_versions(self):
        self.refused('전처리 버전', version='v0')
        self.refused('8개 임시 클래스', class_names=CLASSES[:7])
        for name, change in (('X', lambda x: x[:, :29]), ('X', lambda x: np.full_like(x, np.nan)),
                             ('y', lambda y: y[:-1])):
            data = dataset()
            data[name] = change(data[name])
            self.refused('크기 또는 수치', data)
        data = dataset()
        data['sequence_id'][1] = data['sequence_id'][0]
        self.refused('시퀀스 또는 정답', data)

    def test_recording_codes_are_split_by_number(self):
        self.assertEqual([split_for(code) for code in (1, '10', 11, 12, 13, 16)],
                         ['train', 'train', 'validation', 'validation', 'test', 'test'])
        for code in (0, 17):
            with self.assertRaises(ValueError):
                split_for(code)
        self.assertEqual((display_name('coffee'), display_name('unknown')), ('커피', 'unknown'))


class Train(FolderCase):
    def test_training_saves_a_model_that_predicts_the_same(self):
        output = self.folder / 'model'
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            report = train(self.write(dataset()), output)
        self.assertEqual((report['test']['accuracy'], report['selected_k']), (1.0, 1))
        self.assertEqual(shown.getvalue().count('검증 k='), 3)
        self.assertEqual(report['split_counts'], {'train': 24, 'validation': 8, 'test': 16})
        with (output / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(({row['split'] for row in rows}, len(rows)), ({'validation', 'test'}, 24))
        data = dataset()
        model = KnnModel.load(output)
        self.assertEqual(model.predict(data['X'][-8:].reshape(8, -1).astype(float))[0].tolist(), list(range(8)))

    def test_smaller_k_wins_a_tie(self):
        train_x, train_y = np.array([[0.], [.1], [.2], [9.], [9.1], [9.2]]), np.array([0, 0, 0, 1, 1, 1])
        selection = choose_k(train_x, train_y, np.array([[0.], [9.]]), np.array([0, 1]), ['a', 'b'])
        self.assertEqual((selection.k, [trial['accuracy'] for trial in selection.trials]), (1, [1., 1., 1.]))


class CompareVariants(FolderCase):
    def test_every_variant_is_saved_without_looking_at_the_test_split(self):
        data = dataset()
        data['X'][data['split'] == 'test'] = np.nan
        with contextlib.redirect_stdout(io.StringIO()):
            path = compare_variants(self.write(data, BASE_V2), self.folder / 'variants')
        report = read_json(path)
        self.assertEqual([(row['variant'], row['features_per_frame']) for row in report['results']],
                         [('original', 177), ('local_hands_keep_pose', 177), (LOCAL_VARIANT, 183)])
        self.assertFalse(report['test_evaluated'])
        folder = path.parent / LOCAL_VARIANT
        self.assertEqual(list(load_arrays(folder / 'knn_model.npz')),
                         ['train_X', 'train_y', 'k', 'class_names', 'train_sequence_id'])
        self.assertEqual(SignFeaturePredictor(folder).classes, CLASSES)


class Predict(FolderCase):
    def model_folder(self, **spec):
        """손 모양·위치 분리 모델을 작게 만들어 저장합니다."""
        from ksl.features.hand_local import transform
        base = inputs.base_features(2)
        folder = self.folder / f'model-{len(list(self.folder.iterdir()))}'
        folder.mkdir()
        classes = ['coffee', 'milk']
        KnnModel(transform(base, LOCAL_VARIANT).reshape(2, -1), np.array([0, 1]), classes, 1).save(folder)
        spec = {'base_preprocessing_version': BASE_V2, 'feature_variant': LOCAL_VARIANT, 'class_names': classes,
                'transform_script_sha256': sha256_file(code_identity.TRANSFORM_FILE), **spec}
        (folder / 'preprocessing.json').write_text(json.dumps(spec), encoding='utf-8')
        return folder, base

    def test_one_request(self):
        folder, base = self.model_folder()
        predictor = SignFeaturePredictor(folder)
        for index, word in enumerate(('커피', '우유')):
            answer = predictor.predict(feature_request('one', base[index]))
            self.assertEqual((answer['candidate']['display_name'], answer['neighbor_vote_fraction']), (word, 1.0))
            self.assertIsNone(answer['confidence'])
        self.assertEqual(predictor.model_hash, sha256_file(folder / 'knn_model.npz'))

    def test_models_made_with_the_original_code_still_load(self):
        for digest in code_identity.EQUIVALENT_CODE[0]:
            folder, _ = self.model_folder(transform_script_sha256=digest)
            self.assertEqual(SignFeaturePredictor(folder).k, 1)

    def test_other_models_are_refused(self):
        for spec, reason in (({'transform_script_sha256': '0' * 64}, '변환 코드가 다릅니다'),
                             ({'feature_variant': 'original'}, '분리 모델이 필요'),
                             ({'base_preprocessing_version': BASE_V1}, '분리 모델이 필요'),
                             ({'class_names': ['milk', 'coffee']}, '클래스 구성')):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, reason):
                SignFeaturePredictor(self.model_folder(**spec)[0])


class CodeIdentity(unittest.TestCase):
    """features/hand_local.py나 hands/assignment.py를 고치면 이 시험이 실패합니다. 계산이 같은지 먼저 확인하세요."""

    def test_current_files_are_in_the_table(self):
        for path, group in zip((code_identity.TRANSFORM_FILE, code_identity.ASSIGNMENT_FILE),
                               code_identity.EQUIVALENT_CODE):
            self.assertIn(sha256_file(path), group, path.name)

    def test_only_listed_code_counts_as_the_same(self):
        transform, assignment = code_identity.EQUIVALENT_CODE
        self.assertTrue(all(code_identity.matches_transform(digest) for digest in transform))
        self.assertTrue(all(code_identity.matches_assignment(digest) for digest in assignment))
        self.assertFalse(any(code_identity.matches_transform(digest) for digest in (*assignment, '', None)))
        self.assertTrue(code_identity.same_code('x', 'x'))
        self.assertFalse(code_identity.same_code('x', 'y'))


if __name__ == '__main__':
    unittest.main()
