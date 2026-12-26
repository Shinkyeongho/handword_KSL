"""서버 처리기의 결과가 저장해 둔 기준 영상의 결과와 같은지 비교합니다."""
from dataclasses import dataclass, field
from pathlib import Path

from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file, to_json, write_json
from ..common.folders import RECORDINGS
from ..features.model_input import BASE_SHAPE, XY_VALUES
from ..features.resample import MODEL_FRAMES
from ..models.versions import LOCAL_VALUES
from ..predictions.pipeline import VideoFeaturePipeline
from .progress import require

TOLERANCE = 1e-5
COFFEE_LAST_FRAME = 91


@dataclass(frozen=True)
class Reference:
    """비교 기준입니다. interval_check와 word_check는 화면과 기록에 적는 검사 이름입니다."""
    word: str
    features: Path
    baseline: dict = field(repr=False)
    interval: tuple
    interval_check: str
    word_check: str


def coffee_reference(folder):
    """run_video_pipeline.py --check-coffee의 기준입니다. 전체 1~91프레임을 씁니다."""
    baseline = read_json(folder / 'coffee_reference.json')
    return Reference('coffee', folder / 'coffee_input_features.npz', baseline, (1, COFFEE_LAST_FRAME),
                     '전체 구간·선택 프레임 일치', '기존 커피 후보 재현')


def case_reference(folder, word):
    """단어별 고정 구간의 기준입니다."""
    baseline = read_json(folder / f'{word}.json')
    return Reference(word, folder / f'{word}.npz', baseline, tuple(baseline['frame_interval_1based']),
                     '고정 구간·선택 프레임 일치', '기존 단어 후보 재현')


def same_shapes(report):
    return report['base_shape'] == list(BASE_SHAPE) and report['model_shape'] == [MODEL_FRAMES, LOCAL_VALUES]


def compare(report, features, reference):
    """({검사 이름: 통과 여부}, 정규화 좌표의 가장 큰 차이)를 돌려줍니다."""
    import numpy as np
    baseline, saved = reference.baseline, load_arrays(reference.features)
    before, now = saved['X'][:, :XY_VALUES], features['X'][:, :XY_VALUES]
    return {
        '기준 영상 해시 일치': report['video_sha256'] == baseline['video_sha256'],
        '기존 모델 해시 일치': report['model_sha256'] == baseline['model_sha256'],
        '추출 모델 파일 해시 일치': report['asset_sha256'] == baseline['asset_sha256'],
        reference.interval_check:
            report['frame_interval_1based_inclusive'] == list(reference.interval)
            and report['selected_source_frames_1based'] == baseline['selected_source_frames_1based'],
        '기본·모델 특징 크기 확인': same_shapes(report),
        '검출 마스크 일치': bool(np.array_equal(saved['joint_mask'], features['joint_mask'])),
        '정규화 XY 허용 오차 내 일치': bool(np.allclose(before, now, rtol=TOLERANCE, atol=TOLERANCE)),
        reference.word_check: report['candidate']['class_id'] == baseline['candidate'] == reference.word,
    }, float(np.abs(before - now).max())


def verify(report, output, reference, details):
    """비교 결과를 verification.json에 저장하고 출력합니다. details는 함께 적을 항목입니다."""
    checks, difference = compare(report, load_arrays(output / 'input_features.npz'), reference)
    record = {'checks': checks, 'max_absolute_xy_difference': difference, 'rtol': TOLERANCE, 'atol': TOLERANCE,
              'reference_versions': reference.baseline['versions'], 'current_versions': report['versions'], **details}
    write_json(output / 'verification.json', record, allow_nan=True)
    for name, passed in checks.items():
        print('[PASS]' if passed else '[FAIL]', name)
    print('XY 최대 절대 차이:', difference)
    return all(checks.values())


def save_error(output, error, **details):
    """실패한 이유를 결과 폴더에 남깁니다."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'error.json'
    path.write_text(to_json({'error_type': type(error).__name__, 'message': str(error), **details}), encoding='utf-8')
    return path


def check_case(word, pipeline_dir, reference_dir, output, video=None):
    """기준 영상 하나를 고정 구간으로 다시 처리해 비교합니다."""
    reference = case_reference(reference_dir, word)
    video = video or RECORDINGS / reference.baseline['video_filename']
    if sha256_file(reference.features) != reference.baseline['feature_sha256']:
        raise ValueError('비교 기준 특징 파일이 변경됐습니다.')
    if sha256_file(video) != reference.baseline['video_sha256']:
        raise ValueError('기준 영상의 해시가 다릅니다.')
    try:
        engine = VideoFeaturePipeline(pipeline_dir / 'model', pipeline_dir / 'models')
        report = engine.process(video, output, *reference.interval)
        interval = list(reference.interval)
        print('\n=== 영상 기준 비교 완료 ===')
        print('단어 후보:', report['candidate']['display_name'], '/ 고정 구간:', interval)
        passed = verify(report, output, reference, {
            'case': word, 'reference_frame_interval_1based': interval, 'quality': report['quality'],
            'candidate': report['candidate'],
            'scope': '기존 영상·구간·모델 재사용 회귀 검사. 새 영상의 독립 정확도 평가 아님.'})
        print('검사 기록:', output / 'verification.json')
        require(passed, '기준과 차이가 있습니다. 구간·모델을 바꾸지 말고 검사 기록부터 확인하세요.')
    except Exception as error:
        save_error(output, error)
        raise
