"""준비한 학습 배열로 kNN 모델을 만들고, 검증으로 k를 고른 뒤 시험 데이터로 한 번 평가합니다."""
import collections
import csv
from datetime import datetime, timezone
import time

from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file, write_json, write_rows
from ..datasets.aihub_baseline import VERSION as AIHUB_VERSION
from ..datasets.splits import groups_of, overlapping, splits_without_all_classes
from ..vocabulary import SPLITS
from .knn import KnnModel, choose_k, flatten, metrics
from .versions import BASE_V1

INPUT_SHAPES = {AIHUB_VERSION: (30, 150), BASE_V1: (30, 177)}
DATA_SOURCES = {
    AIHUB_VERSION: 'AIHub supplied 2D landmarks; no live camera evaluation',
    BASE_V1: 'MediaPipe landmarks extracted from AIHub videos; no live camera or app evaluation',
}
CLASS_COUNT = 8


class TrainingData:
    """dataset.npz와 preprocessing.json을 읽고 학습에 써도 되는지 검사합니다."""

    def __init__(self, folder):
        self.spec = read_json(folder / 'preprocessing.json')
        self.path = folder / 'dataset.npz'
        self.version = self.spec.get('preprocessing_version')
        if self.version not in INPUT_SHAPES:
            raise ValueError('지원하는 전처리 버전이 아닙니다.')
        self.classes = self.spec['class_names']
        if len(self.classes) != CLASS_COUNT or len(set(self.classes)) != CLASS_COUNT:
            raise ValueError('8개 임시 클래스 구성을 확인하세요.')
        self._read_arrays()
        self._check_splits()

    def _read_arrays(self):
        import numpy as np
        data = load_arrays(self.path)
        x = data['X'].astype(np.float64)
        self.y, self.split, self.groups, self.sequence = (
            data[name] for name in ('y', 'split', 'subject_group', 'sequence_id'))
        lengths = {len(values) for values in (x, self.y, self.split, self.groups, self.sequence)}
        if x.shape[1:] != INPUT_SHAPES[self.version] or not np.isfinite(x).all() or len(lengths) != 1:
            raise ValueError('입력 배열 크기 또는 수치를 확인하세요.')
        if len(set(self.sequence.tolist())) != len(x) or not np.isin(self.y, np.arange(CLASS_COUNT)).all():
            raise ValueError('시퀀스 또는 정답 라벨이 올바르지 않습니다.')
        self.x = flatten(x)

    def _check_splits(self):
        if set(self.split.tolist()) != set(SPLITS):
            raise ValueError('분할 이름을 확인하세요.')
        self.split_groups = groups_of(self.split, self.groups)
        if overlapping(self.split_groups):
            raise ValueError('촬영 코드 그룹이 학습/평가에 중복됩니다.')
        for name in splits_without_all_classes(self.split, self.y, CLASS_COUNT):
            raise ValueError(f'{name}에 모든 클래스가 있지 않습니다.')

    def part(self, name):
        """분할 하나의 (입력, 정답)입니다."""
        rows = self.split == name
        return self.x[rows], self.y[rows]


def _save_and_check(model, folder, query_x, expected):
    """저장한 모델이 같은 예측을 하는지 다시 읽어 확인합니다."""
    import numpy as np
    model.save(folder)
    if not np.array_equal(KnnModel.load(folder).predict(query_x)[0], expected):
        raise ValueError('저장 후 모델 예측이 원래 예측과 다릅니다.')


def _prediction_rows(data, name, guesses, votes):
    import numpy as np
    for index, guess, fraction in zip(np.flatnonzero(data.split == name), guesses, votes):
        yield {'split': name, 'sequence_id': str(data.sequence[index]), 'subject_group': str(data.groups[index]),
               'actual': data.classes[int(data.y[index])], 'predicted': data.classes[int(guess)],
               'correct': bool(data.y[index] == guess), 'neighbor_vote_fraction': float(fraction)}


def _write_confusion(path, classes, matrix):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['actual / predicted', *classes])
        writer.writerows([label, *row] for label, row in zip(classes, matrix))


def _print_trial(trial):
    print(f"검증 k={trial['k']}: {trial['correct']}/{trial['samples']} ({trial['accuracy']:.1%})", flush=True)


def train(dataset_folder, output):
    """모델, 예측표, 혼동 행렬, 평가 기록을 output에 저장하고 평가 기록을 돌려줍니다."""
    started = time.perf_counter()
    data = TrainingData(dataset_folder)
    train_x, train_y = data.part('train')
    validation_x, validation_y = data.part('validation')
    test_x, test_y = data.part('test')
    selection = choose_k(train_x, train_y, validation_x, validation_y, data.classes, report=_print_trial)
    model = KnnModel(train_x, train_y, data.classes, selection.k)
    guesses, votes = model.predict(test_x)
    results = {'validation': metrics(validation_y, selection.predictions[model.k], data.classes),
               'test': metrics(test_y, guesses, data.classes)}
    output.mkdir(parents=True, exist_ok=True)
    _save_and_check(model, output, test_x, guesses)
    write_rows(output / 'predictions.csv', [
        *_prediction_rows(data, 'validation', selection.predictions[model.k], selection.votes[model.k]),
        *_prediction_rows(data, 'test', guesses, votes)])
    _write_confusion(output / 'test_confusion_matrix.csv', data.classes,
                     results['test']['confusion_matrix_rows_actual_columns_predicted'])
    report = _report(data, selection, results, started)
    write_json(output / 'evaluation.json', report, allow_nan=True)
    write_json(output / 'preprocessing.json', data.spec, allow_nan=True)
    return report


def _report(data, selection, results, started):
    import numpy as np
    return {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'algorithm': 'NumPy kNN, Euclidean, uniform votes',
        'tie_rule': 'Most votes; then least total neighbor distance for tied class; then class index',
        'k_selection_rule': 'Highest validation accuracy among 1/3/5, then smaller k. Test excluded from selection.',
        'selected_k': selection.k, 'train_samples': int((data.split == 'train').sum()),
        'split_counts': dict(collections.Counter(data.split.tolist())),
        'groups': {name: sorted(members) for name, members in data.split_groups.items()}, 'class_names': data.classes,
        'preprocessing_version': data.version, 'dataset_sha256': sha256_file(data.path),
        'validation_trials': selection.trials, **results,
        'numpy_version': np.__version__, 'script_elapsed_seconds': time.perf_counter() - started,
        'limitations': ['8 provisional classes, not the final five-word model', DATA_SOURCES[data.version],
                        'No other/unknown class or unknown rejection evaluated',
                        'Source-code groups separated; real-person identities remain independently unverified',
                        'Small fixed exploratory split; no cross-validation or deployment latency evaluation',
                        'Neighbor vote fraction is not calibrated correctness probability',
                        'Do not repeatedly tune against this already observed test split'],
    }
