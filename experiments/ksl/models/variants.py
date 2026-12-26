"""미리 정한 세 가지 특징 구성을 학습·검증 데이터로만 비교합니다. 시험 데이터는 쓰지 않습니다."""
import time

from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file, write_json
from ..common.folders import latest, new_run_folder
from ..features.hand_local import VARIANTS, transform
from .code_identity import TRANSFORM_FILE
from .knn import K_CANDIDATES, MODEL_FILE, KnnModel, choose_k, flatten, metrics
from .versions import BASE_VERSIONS, LOCAL_VARIANT, experiment_version

# 이미 만든 모델과 파일 해시가 같도록 배열 순서를 유지합니다.
SAVED_ARRAYS = ('train_X', 'train_y', 'k', 'class_names')
LAYOUT = ('앞 118개는 손목 상대 손 XY와 어깨 기준 Pose XY, 다음 59개는 해당 마스크. add_wrists는 마지막에 어깨 기준 양손목 '
          'XY 4개와 마스크 2개 추가. original은 기존 특징 그대로.')
LIMITATIONS = [
    '현재 특징 설계는 이미 본 커피 오답의 영향을 받았다. 그 영상을 맞히는 것은 독립 성능 입증이 아니다.',
    '검증 16개와 8개 임시 클래스의 작은 탐색 실험이다. 반복 탐색은 검증에도 과적합될 수 있다.',
    'local_hands_keep_pose도 어깨 기준 Pose 손목·팔 좌표를 남기므로 순수 손 모양만의 모델은 아니다.',
    '시간축 정렬·새 촬영자 일반화·unknown 거부는 해결하지 않았다.',
    '별도 모델 폴더에 저장했으며 기존 새 영상 예측 도구에는 자동 적용하지 않았다.',
]


def latest_experiment(folder, missing):
    """손 모양·위치 분리 모델이 있는 가장 최근 비교 실험의 comparison.json입니다."""
    return latest((path for path in folder.glob('*/comparison.json')
                   if (path.parent / LOCAL_VARIANT / MODEL_FILE).is_file()), missing)


class ComparisonData:
    """비교에 쓸 학습·검증 부분만 꺼냅니다."""

    def __init__(self, folder):
        self.path = folder / 'dataset.npz'
        self.spec = read_json(folder / 'preprocessing.json')
        self.classes = self.spec['class_names']
        if self.spec.get('preprocessing_version') not in BASE_VERSIONS.values():
            raise ValueError('지원하지 않는 기준선 데이터입니다.')
        data = load_arrays(self.path)
        self.train = self._part(data, 'train')
        self.validation = self._part(data, 'validation')
        if self.train['groups'] & self.validation['groups']:
            raise ValueError('학습·검증 촬영 코드가 중복됩니다.')
        wanted = set(range(len(self.classes)))
        if any(set(part['y'].tolist()) != wanted for part in (self.train, self.validation)):
            raise ValueError('학습·검증에 모든 클래스가 있어야 합니다.')

    @staticmethod
    def _part(data, name):
        rows = data['split'] == name
        return {'x': data['X'][rows], 'y': data['y'][rows], 'ids': data['sequence_id'][rows],
                'groups': set(data['subject_group'][rows].tolist())}


class Probe:
    """이미 틀린 것을 알고 있던 영상입니다. 참고로만 예측하고 k 선택과 점수에는 넣지 않습니다."""

    def __init__(self, report_path, truth, data):
        if truth not in data.classes:
            raise ValueError('참고 영상의 실제 단어를 클래스 이름으로 지정하세요.')
        if read_json(report_path)['preprocessing_version'] != data.spec['preprocessing_version']:
            raise ValueError('참고 영상의 기본 전처리가 다릅니다.')
        features_path = report_path.parent / 'input_features.npz'
        self.truth = truth
        self.features = load_arrays(features_path)['X']
        self.identity = {'report': str(report_path.resolve()), 'report_sha256': sha256_file(report_path),
                         'features_sha256': sha256_file(features_path), 'user_confirmed_truth': truth,
                         'known_before_design': True, 'used_for_k_selection': False}

    def results(self, model, variant):
        features = transform(self.features, variant)
        candidate, votes = model.predict_one(features)
        fixed = {str(k): KnnModel(model.train_x, model.train_y, model.classes, k).predict_one(features)[0]
                 for k in K_CANDIDATES}
        return {'known_error_probe': {'actual': self.truth, 'candidate': candidate, 'neighbor_vote_fraction': votes,
                                      'evaluation_evidence': False},
                'known_error_probe_fixed_k': fixed}


def _variant_spec(spec, variant, values):
    return {**spec, 'base_preprocessing_version': spec['preprocessing_version'],
            'preprocessing_version': experiment_version(variant), 'feature_variant': variant,
            'input_shape': [30, values],
            'feature_weights': '각 좌표·마스크 항의 계수 1. 통계적 표준화와 가중치 탐색 없음.',
            'layout': LAYOUT, 'transform_script_sha256': sha256_file(TRANSFORM_FILE),
            'test_evaluated': False, 'promoted_to_production': False}


def _try_variant(data, variant, folder, probe):
    """특징 구성 하나로 모델을 만들어 저장하고, 검증 결과를 돌려줍니다."""
    import numpy as np
    train_x, validation_x = (flatten(transform(part['x'], variant)) for part in (data.train, data.validation))
    truth, classes = data.validation['y'], data.classes
    selection = choose_k(train_x, data.train['y'], validation_x, truth, classes)
    guesses = selection.predictions[selection.k]
    values = train_x.shape[1] // 30
    result = {'variant': variant, 'features_per_frame': values, 'selected_k': selection.k,
              'validation_trials': selection.trials, 'validation': metrics(truth, guesses, classes),
              'validation_predictions': [
                  {'sequence_id': str(sequence), 'actual': classes[int(y)], 'predicted': classes[int(guess)]}
                  for sequence, y, guess in zip(data.validation['ids'], truth, guesses)]}
    model = KnnModel(train_x, data.train['y'], classes, selection.k)
    folder.mkdir()
    model.save(folder, SAVED_ARRAYS, train_sequence_id=data.train['ids'])
    if not np.array_equal(KnnModel.load(folder).predict(validation_x)[0], guesses):
        raise ValueError('저장 모델 재읽기 예측 불일치')
    if probe:
        result.update(probe.results(model, variant))
    write_json(folder / 'preprocessing.json', _variant_spec(data.spec, variant, values), allow_nan=True)
    write_json(folder / 'validation.json', result, allow_nan=True)
    return result


def _print_result(result):
    score, note = result['validation'], ''
    if 'known_error_probe' in result:
        note = f' / 기존 커피 참고 후보: {result["known_error_probe"]["candidate"]}'
    print(f'{result["variant"]}: 검증 {score["correct"]}/{score["samples"]} ({score["accuracy"]:.1%}), '
          f'k={result["selected_k"]}{note}', flush=True)


def compare_variants(dataset_folder, output, probe_report=None, probe_truth=None):
    """세 구성의 모델과 비교 기록을 새 폴더에 저장하고 comparison.json의 경로를 돌려줍니다."""
    data = ComparisonData(dataset_folder)
    probe = Probe(probe_report, probe_truth, data) if probe_report else None
    target = new_run_folder(output)
    started = time.perf_counter()
    results = []
    for variant in VARIANTS:
        results.append(_try_variant(data, variant, target / variant, probe))
        _print_result(results[-1])
    report = {'dataset': str(data.path.resolve()), 'dataset_sha256': sha256_file(data.path),
              'class_names': data.classes,
              'train_samples': len(data.train['x']), 'validation_samples': len(data.validation['x']),
              'train_groups': sorted(data.train['groups']), 'validation_groups': sorted(data.validation['groups']),
              'candidate_variants_fixed_before_run': list(VARIANTS), 'k_candidates': list(K_CANDIDATES),
              'k_rule': '검증 정확도 우선, 동률이면 작은 k', 'probe_identity': probe.identity if probe else None,
              'results': results, 'elapsed_seconds': time.perf_counter() - started,
              'test_evaluated': False, 'existing_model_changed': False, 'limitations': LIMITATIONS}
    write_json(target / 'comparison.json', report)
    return target / 'comparison.json'
