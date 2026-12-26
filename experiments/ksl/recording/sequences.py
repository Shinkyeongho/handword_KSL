"""약 2~3초 동안의 손 좌표를 시각과 함께 기록합니다. 영상은 저장하지 않습니다.

무엇을 기록하는지(이름 없는 연습, 단어가 정해진 수집)는 PracticePlan과 WordPlan이 정하고,
카메라를 읽고 준비·기록·저장하는 순서는 SequenceRecorder가 맡습니다.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
import time
from uuid import uuid4

from ..common.files import read_json, write_json
from ..common.folders import CODE, DATA, HAND_MODEL, latest
from ..landmarks import SIDES
from ..review.drawing import write_text
from ..review.sequence import SCHEMA
from .live_hands import READY_COLOR, draw_joints, live_detector, outside_image, pack_hands, pressed_key, webcam

PREPARE_SECONDS = 3.0
SAVED_NOTICE_SECONDS = 2
FILES = 'sequence_*.json'
WAITING, PREPARING, RECORDING = 'READY', 'PREPARE', 'RECORDING'
PREPARE_COLOR = (0, 255, 255)
RECORD_COLOR = (0, 0, 255)


class PracticePlan:
    """단어 이름 없이 연습으로 기록합니다."""
    folder = DATA / 'sequences'
    seconds = 2.0
    prefix = ''
    saved_hint = 'SPACE: record again'

    def fields(self, sample_id):
        """기록 파일 앞부분의 설명 항목입니다."""
        return {'sample_id': sample_id, 'label': None, 'purpose': 'unlabeled_practice'}

    def make_folder(self):
        self.folder.mkdir(exist_ok=True)

    def print_start(self):
        print(f'카메라 창 클릭 → 스페이스바 → 3초 준비 → 약 {self.seconds:g}초 자동 기록')

    def print_note(self, data):
        print('연속 좌표 저장 실습 결과입니다. 단어 라벨이 없는 데이터이며 학습 성능을 검증한 것은 아닙니다.')


@dataclass(frozen=True)
class Word:
    word_id: str
    label: str
    person: str
    session: str


class WordPlan(PracticePlan):
    """단어·촬영자·촬영 세션을 정해 두고 학습 후보를 모읍니다."""
    saved_hint = 'SPACE: again'

    def __init__(self, word, seconds):
        self.word = word
        self.seconds = seconds
        self.folder = CODE / 'dataset' / word.word_id / word.person / word.session
        self.prefix = f'{word.word_id} | '

    def fields(self, sample_id):
        word = self.word
        return {'collection_version': 'two-sign-practice-1', 'sample_id': sample_id, 'label': word.label,
                'word_id': word.word_id, 'person_id': word.person, 'session_id': word.session,
                'purpose': 'labelled_practice_not_yet_split', 'split': 'unassigned'}

    def make_folder(self):
        self.folder.mkdir(parents=True, exist_ok=True)

    def print_start(self):
        print(f'수집 단어: {self.word.label} ({self.word.word_id})')
        print(f'촬영자: {self.word.person} / 세션: {self.word.session}')
        print(f'현재 폴더 샘플 수: {len(list(self.folder.glob(FILES)))}')
        super().print_start()

    def print_note(self, data):
        summary = data['summary']
        print(f"단어: {data['label']} ({data['word_id']})")
        print(f"촬영자: {data['person_id']} / 촬영 세션: {data['session_id']}")
        if summary['left_present_frames'] + summary['right_present_frames'] == 0:
            print('주의: 손이 검출된 프레임이 없습니다. 학습에 사용하지 말고 다시 촬영하세요.')
        print('라벨은 촬영자가 지정한 값입니다. 올바른 수어 수행과 학습 적합성을 자동 검증한 것은 아닙니다.')


def summarize(frames):
    """기록한 프레임 수, 실제 속도, 손이 보인 프레임 수를 셉니다."""
    count = len(frames)
    span = frames[-1]['relative_ms'] - frames[0]['relative_ms'] if count > 1 else 0
    present = [[frame['hands'][side]['present'] for side in SIDES] for frame in frames]
    return {
        'frame_count': count, 'captured_frame_span_ms': span,
        'observed_processed_fps': round((count - 1) * 1000 / span, 2) if span > 0 else None,
        'left_present_frames': sum(left for left, _ in present),
        'right_present_frames': sum(right for _, right in present),
        'both_present_frames': sum(all(hands) for hands in present),
        'no_hand_frames': sum(not any(hands) for hands in present),
        'frames_with_issues': sum(bool(frame['issues']) for frame in frames),
        'xy_outside_image_count': sum(outside_image(hand['landmarks']) for frame in frames
                                      for hand in frame['hands'].values() if hand['present'])}


def print_summary(data, plan):
    summary = data['summary']
    count = summary['frame_count']
    print(f'기록 프레임 수: {count}')
    print(f"실제 기록 종료까지 경과: {data['recording_elapsed_seconds']:.3f}초")
    print(f"첫~마지막 프레임 간격: {summary['captured_frame_span_ms'] / 1000:.3f}초")
    print(f"관측 처리 FPS: {summary['observed_processed_fps']}")
    for key, name in (('left_present_frames', '왼손'), ('right_present_frames', '오른손'),
                      ('both_present_frames', '양손 동시'), ('no_hand_frames', '양손 모두 미검출')):
        print(f'{name}: {summary[key]}/{count} 프레임')
    print(f"검출 정보 이상 프레임: {summary['frames_with_issues']}")
    print(f"화면 범위 밖 좌표 수: {summary['xy_outside_image_count']}")
    plan.print_note(data)


def inspect_latest(plan):
    """가장 최근 기록을 다시 읽어, 저장된 요약과 프레임이 맞는지 확인합니다."""
    files = list(plan.folder.glob(FILES))
    if not files:
        print('저장된 시퀀스가 없습니다. 카메라 창에서 스페이스바로 먼저 기록하세요.')
        return
    path = latest(files)
    data = read_json(path)
    if summarize(data['frames']) != data['summary']:
        raise ValueError('저장된 요약과 프레임 내용이 일치하지 않습니다.')
    times = [frame['relative_ms'] for frame in data['frames']]
    if any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError('프레임 시각이 순서대로 증가하지 않습니다.')
    print(f'다시 읽은 파일: {path}')
    print_summary(data, plan)


class SequenceRecorder:
    """READY → PREPARE(준비 3초) → RECORDING → 저장 → READY 순서로 움직입니다."""

    def __init__(self, plan, model_bytes):
        self.plan = plan
        self.model_bytes = model_bytes
        self.model_hash = hashlib.sha256(model_bytes).hexdigest()
        self.state = WAITING
        self.frames = []
        self.size = None
        self.deadline = self.started = self.saved_at = 0.0

    def run(self):
        with webcam() as camera:
            if camera:
                with live_detector(self.model_bytes) as live:
                    self.plan.print_start()
                    print('Q: 종료. 준비/기록 중에는 스페이스바를 무시합니다.')
                    print('사진·영상은 저장하지 않습니다. Q로 중단한 기록은 저장하지 않습니다.')
                    while self._step(camera, live):
                        pass

    def _step(self, camera, live):
        """프레임 하나를 처리합니다. 계속하면 참입니다."""
        import cv2
        success, frame = camera.read()
        now = time.perf_counter()
        if not success:
            print('카메라 읽기 실패. 진행 중이던 기록은 저장하지 않습니다.')
            return False
        height, width = frame.shape[:2]
        self._change_state(now, (width, height))
        hands, issues = pack_hands(live.detect(frame, now))
        if self.state == RECORDING:
            self.frames.append({'relative_ms': round((now - self.started) * 1000, 4), 'hands': hands,
                                'issues': issues})
        self._draw(frame, hands, now)
        cv2.imshow('Record Hand Sequence', frame)
        return self._handle_key(pressed_key())

    def _change_state(self, now, size):
        if self.state == PREPARING and now >= self.deadline:
            self.state, self.started, self.frames, self.size = RECORDING, now, [], size
            print('기록 시작: 양손 동작을 하세요.')
        if self.state == RECORDING and now - self.started >= self.plan.seconds:
            self._save(now - self.started)
            self.state, self.saved_at = WAITING, time.perf_counter()
        if self.state == RECORDING and self.size != size:
            print('카메라 크기가 바뀌어 기록을 취소했습니다.')
            self.state, self.frames = WAITING, []

    def _message(self, now):
        if self.state == PREPARING:
            return f'GET READY: {max(1, math.ceil(self.deadline - now))}', PREPARE_COLOR
        if self.state == RECORDING:
            remaining = max(0, self.plan.seconds - (now - self.started))
            return f'RECORDING: {remaining:.1f}s | Frames: {len(self.frames)}', RECORD_COLOR
        if self.saved_at and time.perf_counter() - self.saved_at < SAVED_NOTICE_SECONDS:
            return f'SAVED | {self.plan.saved_hint} | Q: quit', READY_COLOR
        return 'READY | SPACE: start | Q: quit', READY_COLOR

    def _draw(self, frame, hands, now):
        for hand in hands.values():
            if hand['present']:
                draw_joints(frame, [(x, y) for x, y, _ in hand['landmarks']])
        message, color = self._message(now)
        write_text(frame, self.plan.prefix + message, (10, 30), 0.65, color, 2)
        count = sum(hand['present'] for hand in hands.values())
        write_text(frame, f'Hands: {count}', (10, 60), 0.65, color, 2)

    def _handle_key(self, key):
        if key in (ord('q'), ord('Q')):
            if self.state != WAITING:
                print('준비 또는 기록을 취소했습니다. 진행 중 데이터는 저장하지 않습니다.')
            return False
        if key == ord(' ') and self.state == WAITING:
            self.state, self.deadline = PREPARING, time.perf_counter() + PREPARE_SECONDS
            print('3초 뒤 자동 기록합니다. 양손을 준비하세요.')
        return True

    def _save(self, elapsed):
        import mediapipe as mp
        if not self.frames:
            print('기록된 프레임이 없어 저장하지 않았습니다.')
            return
        width, height = self.size
        sample_id = str(uuid4())
        payload = {
            'schema_version': SCHEMA, **self.plan.fields(sample_id),
            'saved_at_utc': datetime.now(timezone.utc).isoformat(),
            'requested_record_seconds': self.plan.seconds, 'recording_elapsed_seconds': round(elapsed, 4),
            'timestamp_definition': 'monotonic time immediately after camera.read; not sensor exposure time',
            'image': {'width': width, 'height': height, 'mirrored_by_script': False},
            'coordinate_space': 'mediapipe_image_landmarks', 'coordinate_order': ['x', 'y', 'z'],
            'hand_order': list(SIDES), 'mediapipe_version': mp.__version__, 'hand_model_sha256': self.model_hash,
            'summary': summarize(self.frames), 'frames': self.frames}
        self.plan.make_folder()
        path = self.plan.folder / f'sequence_{sample_id}.json'
        write_json(path, payload)
        print(f'\n저장 완료: {path}')
        print_summary(payload, self.plan)


def record(plan):
    """Q를 누를 때까지, 스페이스바를 누를 때마다 한 번씩 기록합니다."""
    if not HAND_MODEL.is_file():
        print(f'모델 파일이 없습니다: {HAND_MODEL}')
        return
    SequenceRecorder(plan, HAND_MODEL.read_bytes()).run()
