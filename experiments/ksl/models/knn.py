"""NumPy로 만든 kNN 분류기와 평가 지표입니다."""
from dataclasses import dataclass

from ..common.arrays import load_arrays
from ..common.files import sha256_file

K_CANDIDATES = (1, 3, 5)
MODEL_FILE = 'knn_model.npz'
SAVED_ARRAYS = ('train_X', 'train_y', 'class_names', 'k')


def predict(train_x, train_y, query_x, k, class_count):
    """가까운 k개의 다수결입니다. 동률이면 거리 합이 작은 쪽, 그래도 같으면 번호가 작은 쪽을 고릅니다."""
    import numpy as np
    if not 1 <= k <= len(train_x):
        raise ValueError('k가 학습 표본 수 범위를 벗어납니다.')
    predictions, fractions = [], []
    for query in query_x:
        distances = np.sqrt(np.sum((train_x - query) ** 2, axis=1))
        nearest = np.argsort(distances, kind='stable')[:k]
        labels, near = train_y[nearest], distances[nearest]
        votes = np.bincount(labels, minlength=class_count)
        tied = np.flatnonzero(votes == votes.max())
        chosen = min(tied, key=lambda label: (float(near[labels == label].sum()), int(label)))
        predictions.append(int(chosen))
        fractions.append(float(votes[chosen] / k))
    return np.asarray(predictions, dtype=np.int64), np.asarray(fractions)


def _ratio(part, whole):
    return part / whole if whole else 0.0


def metrics(truth, predictions, classes):
    """정확도, 분류별 정밀도·재현율·F1, 혼동 행렬(행=실제, 열=예측)을 계산합니다."""
    import numpy as np
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, guess in zip(truth, predictions):
        matrix[int(actual), int(guess)] += 1
    per_class = []
    for index, label in enumerate(classes):
        hits, support = int(matrix[index, index]), int(matrix[index].sum())
        precision, recall = _ratio(hits, int(matrix[:, index].sum())), _ratio(hits, support)
        per_class.append({'class_id': label, 'support': support, 'precision': precision, 'recall': recall,
                          'f1': _ratio(2 * precision * recall, precision + recall)})
    return {'samples': len(truth), 'correct': int((truth == predictions).sum()),
            'accuracy': float((truth == predictions).mean()),
            'macro_f1': sum(row['f1'] for row in per_class) / len(classes),
            'per_class': per_class, 'confusion_matrix_rows_actual_columns_predicted': matrix.tolist()}


def flatten(features):
    """표본마다 한 줄인 float64 배열로 폅니다."""
    import numpy as np
    return features.reshape(len(features), -1).astype(np.float64)


@dataclass
class KnnModel:
    """학습 표본과 k를 들고 있는 모델입니다."""
    train_x: object
    train_y: object
    classes: list
    k: int

    @classmethod
    def load(cls, folder):
        import numpy as np
        saved = load_arrays(folder / MODEL_FILE)
        return cls(saved['train_X'].astype(np.float64), saved['train_y'], saved['class_names'].tolist(),
                   int(saved['k']))

    def save(self, folder, names=SAVED_ARRAYS, **extra):
        """특징의 원래 정밀도인 float32로 저장합니다. 배열 순서(names)가 바뀌면 파일 해시도 달라집니다."""
        import numpy as np
        arrays = {'train_X': self.train_x.astype(np.float32), 'train_y': self.train_y,
                  'class_names': np.asarray(self.classes), 'k': np.asarray(self.k, dtype=np.int64), **extra}
        path = folder / MODEL_FILE
        np.savez_compressed(path, **{name: arrays[name] for name in (*names, *extra)})
        return path

    def predict(self, query_x):
        return predict(self.train_x, self.train_y, query_x, self.k, len(self.classes))

    def predict_one(self, features):
        """한 표본의 (분류 이름, 이웃 투표 비율)입니다. 비율은 정답 확률이 아닙니다."""
        guess, votes = self.predict(flatten(features[None]))
        return self.classes[int(guess[0])], float(votes[0])


@dataclass
class KSelection:
    """검증 데이터로 k를 고른 과정과 결과입니다."""
    k: int
    trials: list
    predictions: dict
    votes: dict


def choose_k(train_x, train_y, query_x, truth, classes, candidates=K_CANDIDATES, report=None):
    """검증 정확도가 가장 높은 k를 고르고, 같으면 작은 k를 고릅니다. 시험 데이터는 받지 않습니다."""
    trials, predictions, votes = [], {}, {}
    for k in candidates:
        predictions[k], votes[k] = predict(train_x, train_y, query_x, k, len(classes))
        score = metrics(truth, predictions[k], classes)
        trials.append({'k': k, **{name: score[name] for name in ('correct', 'samples', 'accuracy', 'macro_f1')}})
        if report:
            report(trials[-1])
    best = min(trials, key=lambda trial: (-trial['accuracy'], trial['k']))
    return KSelection(best['k'], trials, predictions, votes)


def model_hash(folder):
    return sha256_file(folder / MODEL_FILE)
