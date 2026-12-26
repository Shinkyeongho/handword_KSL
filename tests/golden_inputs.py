"""정리하기 전 코드와 지금 코드에 똑같이 넣는 입력입니다. 모두 정해진 난수로 만든 가상 값입니다."""
import copy

import numpy as np

SEED = 20261227
WIDTH, HEIGHT = 640, 480
FRAMES = 47
VARIANTS = ('original', 'local_hands_keep_pose', 'local_hands_keep_pose_add_wrists')
CLASS_NAMES = ['coffee', 'milk', 'cold', 'thanks']
CLASS_COUNT = len(CLASS_NAMES)
HELP_ENVIRONMENT = {'COLUMNS': '200', 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}
SAVED_NAMES = ('ksl_data', 'models', 'recordings', 'samples', 'sequences', 'new_sign.mp4', 'job_api_v0.1_20261106',
               'video_jobs_v0.1_20261109', 'video_spark_stats_v0.1_20261109', 'kafka_job_api_v0.1_20261106',
               'mongo_job_api_v0.1_20261106', 'spark_stats_v0.1_20261106', 'video_pipeline_v0.1_20261109',
               'video_recovery_checks_v0.1_20261109', 'video_reference_checks_v0.1_20261109',
               'video_upload_v0.1_20261109', 'video_word_checks_v0.1_20261109', 'train_aihub_knn.py',
               'hand_local_features.py', 'track_hands_v2_experiment.py', '04_데이터', '새 폴더')


def _random():
    return np.random.default_rng(SEED)


def body_points():
    """(관절 좌표, 검출 여부, 상체 visibility)입니다. 빠진 손과 잘 안 보이는 어깨가 섞여 있습니다."""
    random = _random()
    points = random.uniform(.05, .95, (FRAMES, 59, 3)).astype(np.float32)
    points[:, 53, :2] = [.4, .5] + random.normal(0, .01, (FRAMES, 2))
    points[:, 54, :2] = [.6, .5] + random.normal(0, .01, (FRAMES, 2))
    valid = np.ones((FRAMES, 59), dtype=bool)
    valid[5:9, :21] = False
    valid[8:12, 21:42] = False
    points[~valid] = np.nan
    visibility = random.uniform(.6, 1, (FRAMES, 17))
    visibility[20, 11] = .3
    return points, valid, visibility


def with_times(normalized):
    """정규화한 배열에 프레임 번호, 시각, 단어 구간을 더합니다."""
    times = np.arange(FRAMES) / 30
    return {**normalized, 'source_frame_indices': np.arange(FRAMES), 'timestamps_seconds': times,
            'word_interval_mask': (times >= .1) & (times < 1.4)}


def base_features(count=3):
    """모델 입력 (N, 30, 177)입니다. 검출하지 못한 관절의 좌표는 0입니다."""
    random = _random()
    mask = random.random((count, 30, 59)) > .15
    xy = random.normal(0, 1, (count, 30, 59, 2)).astype(np.float32) * mask[..., None]
    return np.concatenate([xy.reshape(count, 30, 118), mask.astype(np.float32)], axis=-1).astype(np.float32)


def samples():
    """(학습 입력, 학습 정답, 시험 입력, 시험 정답)입니다. 거리가 같은 표본도 들어 있습니다."""
    random = _random()
    train_x = random.integers(-3, 4, (24, 5)).astype(float)
    query_x = random.integers(-3, 4, (40, 5)).astype(float)
    return train_x, np.arange(24) % CLASS_COUNT, query_x, np.arange(40) % CLASS_COUNT


def _hand(index, side, score, x, y):
    return {'detection_index': index, 'categories': [{'name': side, 'score': score}] if side else [],
            'landmarks': [[x + joint * .002, y + joint * .003, 0.] for joint in range(21)]}


def hand_frames(count=160):
    """양손이 움직이다 엇갈리고, 이름이 겹치거나 점수가 낮거나 사라지는 프레임들입니다."""
    random = _random()
    frames, places = [], {'Left': [.3, .6], 'Right': [.7, .6]}
    for number in range(1, count + 1):
        detections = []
        for side, place in places.items():
            step = .25 if random.random() < .04 else .02
            place[:] = np.clip(np.asarray(place) + random.normal(0, step, 2), .05, .95).tolist()
            if random.random() < .82:
                name = side if random.random() < .85 else random.choice(['Left', 'Right', '']).item()
                detections.append(_hand(len(detections), name, round(float(random.uniform(.55, 1)), 3), *place))
        if number % 37 == 0 and detections:
            detections[0]['landmarks'][0][0] = None
        frames.append({'frame_number': number + (12 if number > 100 else 0), 'detections': detections})
    return frames


def request_values():
    """요청 키마다 보낼 입력입니다. 저장된 해시와 비교하므로 항목 순서와 한글도 섞습니다."""
    return {'plain': {'b': [1, 2.5], 'a': None}, 'reordered': {'a': None, 'b': [1, 2.5]},
            'korean': {'단어': '커피', '값': [True, -0.0, 1e-9]}, 'number': 3, 'text': '감사'}


def changed(value, *changes):
    """value의 사본들입니다. (항목 이름, 새 값)을 하나씩 바꾸고, 새 값이 ...이면 그 항목을 뺍니다."""
    yield value
    for name, new in changes:
        other = copy.deepcopy(value)
        if new is ...:
            del other[name]
        else:
            other[name] = new
        yield other


def attempts():
    event = {'schema_version': 1, 'event_id': 'golden-1', 'target_word': '커피', 'predicted_word': '커피',
             'occurred_at': '2026-11-20T01:00:10Z'}
    times = ('2026-11-20T01:00:10+00:00', '2026-11-20T01:00:10.5Z', '2026-11-20T01:00:10.1234Z',
             '2026-11-20T10:00:10+09:00', '2026-11-20 01:00:10Z', '2026-13-20T01:00:10Z', 5)
    return list(changed(event, ('schema_version', True), ('schema_version', 2), ('event_id', '한글'), ('event_id', ''),
                        ('event_id', 'a' * 129), ('target_word', '기타'), ('predicted_word', '기타'),
                        ('predicted_word', None), ('predicted_word', '모름'), ('predicted_word', ...), ('note', 1),
                        *(('occurred_at', value) for value in times)))


def _team_event():
    place = '7b1f2c3d-0000-4000-8000-00000000000'
    return {'schema_version': 1, 'event_id': f'{place}1', 'event_type': 'recognition_result', 'source': 'practice',
            'outcome': 'correct', 'word': '감사', 'predicted_word': '감사', 'event_time': '2026-11-20T04:05:06.123Z',
            'user_id': f'{place}2', 'session_id': f'{place}3', 'lesson_id': 'lesson-1', 'app_version': '1.0',
            'model_version': 'm1', 'device': 'test', 'seq': 3, 'attempt': 1}


def team_events():
    return list(changed(_team_event(), ('predicted_word', ...), ('word', '물'), ('event_time', '어제'),
                        ('schema_version', 2), ('event_id', ...)))


def team_batches():
    batch = {'sent_at': '2026-11-20T04:05:07Z', 'count': 1, 'events': [_team_event()]}
    events = changed(_team_event(), ('event_type', 'retry'), ('source', 'free'), ('outcome', 'wrong'), ('seq', -1),
                     ('seq', True), ('attempt', 0), ('device', ' '), ('device', 'x' * 257), ('lesson_id', ...),
                     ('user_id', 'not-uuid'), ('user_id', _team_event()['user_id'].upper()))
    batches = [{**batch, 'events': [event]} for event in events]
    return [*batches, *changed(batch, ('count', 2), ('count', True), ('sent_at', 'now'), ('sent_at', ...), ('more', 1),
                               ('events', []), ('events', [1]), ('events', {})), None, []]


def feature_inputs():
    """작업 API가 받는 특징 요청입니다. 값이 많아 결과에는 거부 이유만 남깁니다."""
    base = base_features(1)[0]
    request = {'schema_version': 'sign-feature-request-experiment-v1', 'request_id': 'golden',
               'preprocessing_version': 'mediapipe-xy59-mask59-nearest30-assignment-v2-v1',
               'input_kind': 'normalized_xy118_mask59', 'features': base.tolist()}
    no_hands, bad_mask, hidden = base.copy(), base.copy(), base.copy()
    no_hands[:, :84] = 0
    no_hands[:, 118:160] = 0
    bad_mask[0, 118] = .5
    hidden[0, 118], hidden[0, 0] = 0, 1
    return [None, 1, *changed(
        request, ('schema_version', 'v0'), ('request_id', ' '), ('request_id', ...), ('preprocessing_version', 'v1'),
        ('input_kind', 'xyz'), ('features', ...), ('features', base[:29].tolist()), ('features', [['1'] * 177] * 30),
        ('features', no_hands.tolist()), ('features', bad_mask.tolist()), ('features', hidden.tolist()),
        ('features', [[1e300] * 177] * 30))]


def outcome(check, value):
    """검사 결과를 비교할 수 있게 적습니다. 거부하면 오류 종류와 이유입니다."""
    try:
        return {'accepted': check(copy.deepcopy(value))}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return {'refused': f'{type(error).__name__}: {error}'}
