"""실험 폴더의 위치와, 폴더를 옮기기 전에 저장된 경로를 다룹니다."""
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[2]
CODE = EXPERIMENTS / '03_실습코드'
PIPELINES = EXPERIMENTS / '02_파이프라인'
DATA = EXPERIMENTS / '04_데이터'
KSL_DATA = DATA / 'ksl_data'
MODELS = DATA / 'models'
RECORDINGS = DATA / 'recordings'

VIDEO_UPLOAD = PIPELINES / 'video_upload_v0.1_20261109'
VIDEO_PIPELINE = PIPELINES / 'video_pipeline_v0.1_20261109'
VIDEO_JOBS = PIPELINES / 'video_jobs_v0.1_20261109'
VIDEO_STATS = PIPELINES / 'video_spark_stats_v0.1_20261109'
COFFEE_VIDEO = RECORDINGS / 'webcam_20261105_151643_813679.mp4'

HAND_MODEL = MODELS / 'hand_landmarker.task'
POSE_MODEL = MODELS / 'pose_landmarker_lite.task'

# 폴더를 정리하기 전에는 아래 이름이 모두 실험 폴더 바로 아래에 있었습니다.
MOVED_PIPELINES = (
    'job_api_v0.1_20261106', 'kafka_job_api_v0.1_20261106', 'mongo_job_api_v0.1_20261106',
    'spark_stats_v0.1_20261106', 'video_jobs_v0.1_20261109', 'video_pipeline_v0.1_20261109',
    'video_recovery_checks_v0.1_20261109', 'video_reference_checks_v0.1_20261109',
    'video_spark_stats_v0.1_20261109', 'video_upload_v0.1_20261109', 'video_word_checks_v0.1_20261109',
)
MOVED_DATA = ('ksl_data', 'models', 'recordings', 'samples', 'sequences', 'new_sign.mp4')
MOVED_SCRIPTS = (
    'assign_hands_experiment.py', 'batch_assignment_experiment.py', 'build_aihub_word_segments.py',
    'build_mediapipe177_pilot.py', 'camera_test.py', 'check_aihub_training_inputs.py', 'check_aws_mongodb.py',
    'check_spark_environment.py', 'collect_sign_samples.py', 'compare_hand_local_features.py',
    'compare_new_video_models.py', 'diagnose_hand_labels.py', 'export_prediction_bundle.py', 'extract_ksl_batch.py',
    'extract_one_video.py', 'hand_local_features.py', 'hand_test.py', 'normalize_mediapipe177_pilot.py',
    'predict_feature_json.py', 'predict_mediapipe_video.py', 'prepare_aihub_baseline.py', 'prepare_aihub_word_clip.py',
    'prepare_assignment_v2_baseline.py', 'prepare_ksl_subset.py', 'prepare_mediapipe_baseline.py',
    'record_hand_sequence.py', 'record_webcam_clip.py', 'replay_hand_sequence.py', 'resample_xy30_pilot.py',
    'review_aihub_video.py', 'review_mediapipe177.py', 'review_model_input.py', 'review_new_prediction.py',
    'review_raw_hands.py', 'review_video_coordinates.py', 'run_aws_pipeline.py', 'run_mediapipe_batch.py',
    'save_hand_sample.py', 'select_gesture_interval.py', 'serve_feature_api.py', 'test_feature_api.py',
    'track_hands_pilot.py', 'track_hands_v2_experiment.py', 'train_aihub_knn.py',
)
NEW_PARENTS = {name: parent
               for parent, names in ((PIPELINES, MOVED_PIPELINES), (DATA, MOVED_DATA), (CODE, MOVED_SCRIPTS))
               for name in names}


def resolve_saved_path(value):
    """결과 파일에 적힌 경로를 현재 폴더 위치로 바꿉니다. 옮기지 않은 경로는 그대로 돌려줍니다."""
    path = Path(value)
    if path.is_absolute() and path.is_relative_to(EXPERIMENTS):
        parts = path.relative_to(EXPERIMENTS).parts
        if parts and parts[0] in NEW_PARENTS:
            return NEW_PARENTS[parts[0]].joinpath(*parts)
    return path


def stamp():
    """결과 폴더와 파일 이름에 쓰는 UTC 시각입니다."""
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def new_run_folder(base):
    """실행할 때마다 시각 이름의 새 폴더를 만듭니다. 이미 있으면 오류입니다."""
    folder = base / stamp()
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def latest(paths, message=None):
    """가장 최근에 바뀐 파일을 고릅니다. 하나도 없으면 message로 알립니다."""
    paths = list(paths)
    if not paths and message:
        raise FileNotFoundError(message)
    return max(paths, key=lambda path: path.stat().st_mtime)


def require_empty(folder, message):
    """이전 결과를 덮어쓰지 않도록, 이미 파일이 있는 폴더면 멈춥니다."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(message)


def latest_recording(folder, message):
    """가장 최근 웹캠 영상입니다. 저장 중이던 임시 파일은 제외합니다."""
    return latest((path for path in folder.glob('webcam_*.mp4') if not path.name.endswith('.part.mp4')), message)
