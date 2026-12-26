"""정리하기 전 코드(98de988)의 계산 결과를 tests/golden에 저장합니다.

자동 검사는 정리한 코드가 이 결과와 같은지 봅니다. 입력은 모두 정해진 난수로 만든 가상 값입니다.
사용: python evidence/refactoring-20261227/tools/make_golden.py
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = '98de9883940b9f605fee0da169c54ff2a211ed83'
LESSONS = 'experiments/03_실습코드'
JOB_API = 'experiments/02_파이프라인/job_api_v0.1_20261106'
EVENTS = 'experiments/team-event-validation'
sys.path.insert(0, str(ROOT / 'tests'))

import golden_inputs as inputs


def git(*words):
    return subprocess.run(['git', '-c', 'core.quotepath=false', *words], cwd=ROOT, check=True, capture_output=True).stdout


def restore(target):
    """원래 파일을 git 기록에서 꺼내고, 계산에 쓰는 폴더들을 import 경로에 넣습니다."""
    for name in git('ls-tree', '-r', '--name-only', ORIGINAL, 'experiments').decode('utf-8').splitlines():
        if name.endswith('.py'):
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(git('show', f'{ORIGINAL}:{name}'))
    sys.path += [str(target / folder) for folder in (LESSONS, JOB_API, EVENTS)]


def help_text(path):
    """--help 출력입니다. 옵션을 읽지 않는 명령은 --help로도 검사가 실행되므로 부르지 않습니다."""
    if 'argparse' not in path.read_text(encoding='utf-8'):
        return None
    child = subprocess.run([sys.executable, '-B', str(path), '--help'], cwd=path.parent, capture_output=True, text=True,
                           encoding='utf-8', env={**os.environ, **inputs.HELP_ENVIRONMENT}, check=True, timeout=60)
    return child.stdout


def help_texts(target):
    """지금도 남아 있는 명령의 원래 --help 출력입니다. 옵션이 없는 명령은 null입니다."""
    names = [path.relative_to(ROOT).as_posix() for folder in ('02_파이프라인', '03_실습코드', 'team-event-validation')
             for path in sorted((ROOT / 'experiments' / folder).rglob('*.py'))]
    with ThreadPoolExecutor(3) as pool:
        return dict(zip(names, pool.map(help_text, [target / name for name in names])))


def saved_paths():
    """폴더를 정리하기 전의 경로를 지금 위치로 바꾸는 표입니다."""
    import project_paths
    base = Path(project_paths.__file__).resolve().parents[1]
    return {name: Path(project_paths.resolve_saved_path(str(base / name / '파일'))).relative_to(base).as_posix()
            for name in inputs.SAVED_NAMES}


def feature_results():
    from hand_local_features import transform
    from normalize_mediapipe177_pilot import normalize
    from resample_xy30_pilot import select_frames
    points, valid, visibility = inputs.body_points()
    normalized, error = normalize(points, valid, visibility, inputs.WIDTH, inputs.HEIGHT)
    selected, rows = select_frames(inputs.with_times(normalized))
    base = inputs.base_features()
    arrays = {f'normalized_{name}': value for name, value in normalized.items()}
    arrays.update({f'selected_{name}': value for name, value in selected.items()}, selected_rows=rows,
                  normalize_error=np.asarray(error))
    arrays.update({f'transform_{name}': transform(base, name) for name in inputs.VARIANTS})
    return arrays


def model_results():
    from train_aihub_knn import metrics, predict
    train_x, train_y, query_x, truth = inputs.samples()
    results = {}
    for k in (1, 3, 5):
        guesses, votes = predict(train_x, train_y, query_x, k, inputs.CLASS_COUNT)
        results[str(k)] = {'guesses': guesses.tolist(), 'votes': votes.tolist(),
                           'metrics': metrics(truth, guesses, inputs.CLASS_NAMES)}
    return results


def assignment_results():
    from track_hands_pilot import assign
    from track_hands_v2_experiment import assign_v2
    frames = inputs.hand_frames()
    return {'v1': assign(frames, inputs.HEIGHT / inputs.WIDTH), 'v2': assign_v2(frames, inputs.HEIGHT / inputs.WIDTH)}


def request_fingerprints(folder):
    """원래 서버에 접수해 SQLite에 저장된 요청 해시를 읽습니다."""
    from serve_job_api import JobService
    predictor = SimpleNamespace(predict=lambda value: {}, model_hash='')
    service = JobService(folder / 'jobs.sqlite3', predictor, validator=lambda value: None, capacity=100)
    for key, value in inputs.request_values().items():
        service.submit({'client_request_id': key, 'input': value})
    service.executor.shutdown(wait=True)
    with service.connect() as connection:
        return {row[0]: row[1] for row in connection.execute('SELECT client_request_id, fingerprint FROM jobs')}


def format_results():
    """요청과 이벤트의 형식 검사가 무엇을 받고 어떤 이유로 거부하는지입니다."""
    from learning_attempt_contract import validate_attempt
    from learning_attempt_test_api import normalize_team_attempt, validate_team_sample
    from serve_job_api import validate_input
    return {name: [inputs.outcome(check, value) for value in values] for name, check, values in (
        ('attempts', validate_attempt, inputs.attempts()),
        ('team_events', normalize_team_attempt, inputs.team_events()),
        ('team_batches', validate_team_sample, inputs.team_batches()),
        ('feature_inputs', validate_input, inputs.feature_inputs()))}


def main():
    golden = ROOT / 'tests' / 'golden'
    golden.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        restore(Path(folder))
        np.savez_compressed(golden / 'features.npz', **feature_results())
        results = {'original_commit': ORIGINAL, 'knn': model_results(), 'assignment': assignment_results(),
                   'request_fingerprints': request_fingerprints(Path(folder)), 'saved_paths': saved_paths(),
                   **format_results()}
        texts = help_texts(Path(folder))
    for name, value in (('results.json', results), ('help.json', texts)):
        (golden / name).write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
