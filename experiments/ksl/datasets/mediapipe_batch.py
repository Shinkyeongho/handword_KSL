"""영상마다 다섯 단계(손 검출 → 좌우 배정 → 상체 → 정규화 → 30프레임)를 차례로 실행합니다.

단계는 각각의 명령을 자식 프로세스로 실행하고 출력을 로그에 남깁니다. 영상, 구간, 모델, 코드,
라이브러리 버전이 모두 같은 완료 기록이 있으면 결과 파일의 해시를 확인한 뒤 다시 씁니다.
"""
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from ..common.commands import utf8_environment
from ..common.files import read_json, sha256_file, to_json, write_json
from ..common.folders import CODE, resolve_saved_path, stamp
from ..models.code_identity import code_files
from .aihub_segments import SCHEMA as SEGMENT_SCHEMA

TOOLS = ('review_raw_hands.py', 'track_hands_pilot.py', 'build_mediapipe177_pilot.py',
         'normalize_mediapipe177_pilot.py', 'resample_xy30_pilot.py')
MODEL_NAMES = ('hand_landmarker.task', 'pose_landmarker_lite.task')
LIBRARY = ('landmarks.py', 'common/*.py', 'vision/*.py', 'hands/*.py', 'features/*.py',
           'datasets/assigned_coordinates.py', 'datasets/normalized.py')
PILOTS = ('NIA_SL_WORD0115_REAL11_F', 'NIA_SL_WORD0815_REAL12_F', 'NIA_SL_WORD1248_REAL11_F',
          'NIA_SL_WORD1290_REAL11_F', 'NIA_SL_WORD1377_REAL11_F', 'NIA_SL_WORD1378_REAL11_F',
          'NIA_SL_WORD1544_REAL11_F', 'NIA_SL_WORD1245_REAL11_F')


@dataclass(frozen=True)
class Job:
    """처리할 영상 하나입니다."""
    sequence: str
    segment_path: Path
    segment: dict
    video: Path


def plan(data_root, scope):
    """처리할 영상 목록을 만듭니다. pilot8은 먼저 확인한 표본 8개, all은 전체입니다."""
    jobs = {}
    for path in (data_root / 'aihub_word_segments').rglob('*.json'):
        segment = read_json(path)
        if segment.get('schema_version') != SEGMENT_SCHEMA or segment.get('angle') != 'F':
            continue
        sequence = segment['sequence_id']
        if sequence in jobs:
            raise ValueError(f'중복 구간: {sequence}')
        video = resolve_saved_path(segment['source_video']).resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        jobs[sequence] = Job(sequence, path.resolve(), segment, video)
    wanted = list(PILOTS) if scope == 'pilot8' else sorted(jobs)
    if not wanted:
        raise ValueError('실행 대상이 없습니다.')
    missing = [sequence for sequence in wanted if sequence not in jobs]
    if missing:
        raise ValueError(f'구간 메타데이터 누락: {missing}')
    return [jobs[sequence] for sequence in wanted]


def check_tools(data_root):
    """단계 명령과 모델 파일이 있는지 확인하고, 모델 폴더를 돌려줍니다."""
    model_root = data_root.resolve().parent / 'models'
    for path in [*(CODE / name for name in TOOLS), *(model_root / name for name in MODEL_NAMES)]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if '--no-preview' not in (CODE / 'track_hands_pilot.py').read_text(encoding='utf-8'):
        raise ValueError('track_hands_pilot.py를 최신 파일로 복사하세요.')
    return model_root


def library_versions():
    import cv2
    return {'python': sys.version, 'mediapipe': importlib.metadata.version('mediapipe'),
            'numpy': importlib.metadata.version('numpy'), 'opencv': cv2.__version__}


def run_stage(script, arguments, prefix, log):
    """단계 하나를 실행합니다. prefix가 있으면 출력에서 그 뒤에 적힌 저장 경로를 찾아 돌려줍니다."""
    command = [sys.executable, '-X', 'utf8', str(script), *map(str, arguments)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                            errors='replace', env=utf8_environment(PYTHONUTF8='1'))
    log.write('\n실행 인수: ' + json.dumps(command, ensure_ascii=False) + '\n' + result.stdout + '\n')
    log.flush()
    if result.returncode:
        raise RuntimeError(f'{script.name} 실행 실패. 로그를 확인하세요.')
    if prefix is None:
        return None
    saved = [line[len(prefix):].strip() for line in result.stdout.splitlines() if line.startswith(prefix)]
    if len(saved) != 1:
        raise ValueError(f'{script.name}의 저장 경로를 특정할 수 없습니다.')
    path = Path(saved[0]).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def cache_valid(receipt, fingerprint):
    """완료 기록의 지문이 같고, 결과 파일이 모두 그대로이면 참입니다."""
    if not receipt.is_file():
        return False
    saved = read_json(receipt)
    return saved.get('fingerprint') == fingerprint and bool(saved.get('outputs_sha256')) and all(
        resolve_saved_path(path).is_file() and sha256_file(resolve_saved_path(path)) == expected
        for path, expected in saved['outputs_sha256'].items())


def _fingerprint(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class Batch:
    """한 번의 배치 실행입니다. 영상 하나가 실패해도 나머지를 계속합니다."""

    def __init__(self, data_root, scope, jobs, model_root):
        self.data_root = data_root
        self.scope = scope
        self.jobs = jobs
        self.versions = library_versions()
        self.code_identity = {
            'tools': {name: sha256_file(CODE / name) for name in (*TOOLS, 'run_mediapipe_batch.py')},
            'library': {name: sha256_file(path) for name, path in code_files(*LIBRARY).items()},
            'models': {name: sha256_file(model_root / name) for name in MODEL_NAMES}, 'versions': self.versions}
        self.output = data_root / 'mediapipe_batch_v1'
        self.output.mkdir(parents=True, exist_ok=True)
        self.run_id = stamp()

    def run(self):
        """전체를 처리하고 (결과 목록, 결과표 경로)를 돌려줍니다. 결과표는 영상마다 다시 저장합니다."""
        results = []
        report = self.output / f'batch_{self.run_id}.json'
        for index, job in enumerate(self.jobs, 1):
            print(f'[{index}/{len(self.jobs)}] {job.sequence}', flush=True)
            results.append(self._process(job))
            write_json(report, {'scope': self.scope, 'planned': len(self.jobs), 'processed': len(results),
                                'results': results, 'training': False}, allow_nan=True)
        return results, report

    def _process(self, job):
        folder = self.output / job.sequence
        folder.mkdir(parents=True, exist_ok=True)
        raw_path = self.data_root / 'raw_hand_diagnostics' / job.video.parent.name / f'{job.sequence}.json'
        identity = {**self.code_identity, 'video': sha256_file(job.video), 'segment': sha256_file(job.segment_path),
                    'raw_sha256': sha256_file(raw_path) if raw_path.exists() else None}
        row = {'sequence_id': job.sequence, 'class_id': job.segment['class_id'],
               'signer_group': job.segment['signer_group']}
        receipt, log_path = folder / 'complete.json', folder / f'{self.run_id}.log'
        try:
            if cache_valid(receipt, _fingerprint(identity)):
                row.update(status='reused', final_npz=read_json(receipt)['final_npz'])
                print('  이전 완료 결과의 해시 확인 후 재사용', flush=True)
            else:
                final = self._run_stages(job, raw_path, log_path, identity, receipt)
                row.update(status='created', final_npz=str(final))
                print('  완료', flush=True)
        except Exception as error:
            row.update(status='failed', error=str(error), log=str(log_path))
            print(f'  실패: {error}', flush=True)
        return row

    def _run_stages(self, job, raw_path, log_path, identity, receipt):
        """다섯 단계를 실행하고 완료 기록을 남깁니다. 마지막 단계의 파일 경로를 돌려줍니다."""
        with log_path.open('x', encoding='utf-8') as log:
            def stage(number, title, arguments, prefix):
                print(f'  {number}/5 {title}', flush=True)
                return run_stage(CODE / TOOLS[number - 1], arguments, prefix, log)

            stage(1, '손 검출 또는 기존 원시 결과 확인', ['--video', job.video, '--no-preview'], None)
            self._check_raw_versions(read_json(raw_path))
            pilot = stage(2, '좌우 손 배정', ['--raw', raw_path, '--no-preview'], '실험 결과:')
            combined = stage(3, '상체 추출 및 177개 좌표 저장',
                             ['--raw', raw_path, '--pilot', pilot, '--segment', job.segment_path], 'NPZ:')
            normalized = stage(4, 'XY 정규화', ['--coordinates', combined], '저장:')
            final = stage(5, '단어 구간 30프레임 선택', ['--normalized', normalized], '저장:')
        artifacts = [raw_path, pilot]
        for path in (combined, normalized, final):
            artifacts += [path, path.with_suffix('.json')]
        # 첫 실행에서 새로 생긴 원시 검출의 해시를 완료 지문에 반영합니다.
        self._save_receipt(receipt, {**identity, 'raw_sha256': sha256_file(raw_path)}, artifacts, final)
        return final

    def _check_raw_versions(self, raw):
        if raw['mediapipe_version'] != self.versions['mediapipe'] or raw['opencv_version'] != self.versions['opencv']:
            raise ValueError('기존 원시 검출의 라이브러리 버전이 현재와 다릅니다. 자동 덮어쓰기는 하지 않습니다.')

    def _save_receipt(self, receipt, identity, artifacts, final):
        """임시 파일에 쓴 뒤 이름을 바꿔, 쓰다 만 완료 기록이 남지 않게 합니다."""
        record = {'fingerprint': _fingerprint(identity), 'input_identity': identity, 'final_npz': str(final),
                  'outputs_sha256': {str(path.resolve()): sha256_file(path) for path in artifacts}, 'training': False,
                  'limitations': '배정 성공은 관절 위치 정확도를 보장하지 않음. 클래스·촬영 코드 분리를 유지하며 학습하지 않음.'}
        temporary = receipt.with_name(f'complete_{self.run_id}.tmp')
        temporary.write_text(to_json(record), encoding='utf-8')
        temporary.replace(receipt)
