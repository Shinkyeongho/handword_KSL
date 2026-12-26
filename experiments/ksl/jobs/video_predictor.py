"""저장한 영상을 처리해 단어 후보를 만드는, 영상 작업용 예측기입니다."""
import hashlib
import json
from pathlib import Path
import uuid

from ..common.files import read_json, sha256_file
from ..models.code_identity import code_files
from ..models.predictor import SignFeaturePredictor
from .errors import ApiError, ProcessingError
from .records import now

VERSION = 'server-video-job-pipeline-v1'
PIPELINE_COMMAND = 'run_video_pipeline.py'
LIBRARY = ('landmarks.py', 'vocabulary.py', 'common/*.py', 'vision/*.py', 'hands/*.py', 'features/*.py',
           'models/*.py', 'predictions/pipeline.py')


def pipeline_hash(folder):
    """코드, 모델, 검출기 파일을 하나로 묶은 해시입니다. API와 워커가 같은 것을 쓰는지 비교합니다."""
    files = {path.relative_to(folder).as_posix(): path for name in ('model', 'models')
             for path in (folder / name).rglob('*') if path.is_file() and '__pycache__' not in path.parts}
    files.update({f'ksl/{name}': path for name, path in code_files(*LIBRARY).items()})
    hashes = {name: sha256_file(path) for name, path in files.items()}
    return hashlib.sha256(json.dumps({'version': VERSION, 'files': hashes}, sort_keys=True).encode()).hexdigest()


class VideoPredictor:
    """접수만 하는 API는 load_engine=False로 만들어 무거운 처리기를 읽지 않습니다."""

    def __init__(self, folder, store, results, load_engine=False):
        folder = Path(folder).resolve()
        if not (folder / PIPELINE_COMMAND).is_file():
            raise ValueError('영상 처리 모듈 경로를 확인하세요.')
        self.store = store
        self.results = Path(results)
        self.pipeline_hash = pipeline_hash(folder)
        self.model_hash = SignFeaturePredictor(folder / 'model').model_hash
        self.engine = None
        if load_engine:
            from ..predictions.pipeline import VideoFeaturePipeline
            self.engine = VideoFeaturePipeline(folder / 'model', folder / 'models')

    def predict(self, value):
        """접수한 뒤 코드나 영상이 바뀌었으면 처리하지 않고 이유를 코드로 알립니다."""
        if value.get('pipeline_sha256') != self.pipeline_hash:
            raise ProcessingError('PIPELINE_VERSION_MISMATCH')
        try:
            record, path = self.store.get(value['file_id'])
        except ApiError as error:
            raise ProcessingError(error.code) from error
        if record['sha256'] != value['video_sha256']:
            raise ProcessingError('VIDEO_HASH_MISMATCH')
        output = self.results / f"{now().replace(':', '').replace('+', '_')}_{uuid.uuid4().hex}"
        interval = value['frame_interval']
        try:
            report = self.engine.process(path, output, interval['start'], interval['end'])
            result = read_json(output / 'response.json')
        except Exception as error:
            raise ProcessingError('VIDEO_PROCESSING_FAILED') from error
        # 앱에 돌려주는 결과에는 서버 안의 파일 경로를 넣지 않습니다.
        return {**result, 'video_processing': {
            'file_id': value['file_id'], 'video_sha256': record['sha256'], 'frame_interval': interval,
            'pipeline_version': VERSION, 'pipeline_sha256': self.pipeline_hash,
            'selected_source_frames_1based': report['selected_source_frames_1based'],
            'base_shape': report['base_shape'], 'model_shape': report['model_shape']}}
