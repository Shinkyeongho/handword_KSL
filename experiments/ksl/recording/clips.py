"""노트북 웹캠에서 5초 영상을 녹화하고, 저장한 파일을 끝까지 다시 읽어 확인합니다."""
from datetime import datetime, timezone
import math
from pathlib import Path
import time

from ..common.files import write_json
from ..hands.tracking import WEBCAM_SCHEMA
from ..review.drawing import fit
from ..vision.video import opened, read_frames
from .live_hands import pressed_key

FONT_FILE = Path('C:/Windows/Fonts/malgun.ttf')
RECORD_SECONDS = 5.0
SAVED_NOTICE_SECONDS = 5
CAMERA_SIZE = (1280, 720)
PREVIEW_SIZE = (1100, 700)
BANNER_HEIGHT = 110
WINDOW = '수어 촬영 - SPACE 녹화 / Q 종료'
READY, COUNTDOWN, RECORDING = 'ready', 'countdown', 'recording'
GREEN, YELLOW, RED, WHITE = (80, 230, 80), (255, 220, 0), (255, 80, 80), (255, 255, 255)


def recording_fps(timestamps):
    """실제로 읽은 시각의 평균 간격으로 FPS를 구합니다."""
    if len(timestamps) < 2:
        raise ValueError('저장할 프레임이 부족합니다.')
    if not all(math.isfinite(t) for t in timestamps) \
            or any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError('프레임 수집 시각이 정상적으로 증가하지 않습니다.')
    return (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])


def _write_video(path, frames, fps, size):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    try:
        if not writer.isOpened():
            raise RuntimeError('MP4 저장기를 열 수 없습니다. 저장 폴더 권한과 코덱을 확인하세요.')
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _count_saved_frames(path, size):
    """파일이 생겼는지만 보지 않고, 모든 프레임을 실제로 다시 읽습니다."""
    decoded = 0
    with opened(path, '저장 파일을 다시 열지 못했습니다.') as capture:
        for frame in read_frames(capture):
            if (frame.shape[1], frame.shape[0]) != size:
                raise RuntimeError('저장 영상 크기 검사 실패')
            decoded += 1
    return decoded


def save_clip(frames, timestamps, output, started_at, requested_seconds, device):
    """임시 이름으로 저장하고 확인이 끝난 뒤에만 정식 이름으로 바꿉니다. (경로, 촬영 기록)을 돌려줍니다."""
    import cv2
    fps = recording_fps(timestamps)
    height, width = frames[0].shape[:2]
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError('녹화 도중 영상 크기가 달라졌습니다.')
    output.mkdir(parents=True, exist_ok=True)
    name = datetime.now().astimezone().strftime('webcam_%Y%m%d_%H%M%S_%f')
    path, temporary = output / f'{name}.mp4', output / f'{name}.part.mp4'
    _write_video(temporary, frames, fps, (width, height))
    decoded = _count_saved_frames(temporary, (width, height))
    if decoded != len(frames):
        raise RuntimeError(f'저장 후 프레임 검사 실패: 원본 {len(frames)} / 재읽기 {decoded}. 임시 파일: {temporary}')
    if path.exists():
        raise FileExistsError(path)
    temporary.rename(path)
    metadata = {
        'schema_version': WEBCAM_SCHEMA, 'video': str(path.resolve()), 'recording_started_at': started_at,
        'camera_index': device, 'requested_seconds': requested_seconds, 'frames': len(frames),
        'width': width, 'height': height, 'encoded_fps': fps, 'encoded_duration_seconds': len(frames) / fps,
        'observed_first_to_last_seconds': timestamps[-1] - timestamps[0], 'frame_offsets_seconds': timestamps,
        'timing_note': '실측 프레임 간격의 평균 FPS로 저장. 실제 수집 시각은 별도 기록.',
        'mirrored': False, 'overlays_in_saved_video': False, 'audio_recorded': False,
        'decode_verified_frames': decoded, 'opencv_version': cv2.__version__}
    write_json(path.with_suffix('.json'), metadata)
    return path, metadata


class Banner:
    """미리보기 위쪽에 한글 안내를 그립니다. 저장하는 영상에는 들어가지 않습니다."""

    def __init__(self):
        from PIL import ImageFont
        if not FONT_FILE.is_file():
            raise FileNotFoundError('한글 화면 표시에 필요한 맑은 고딕 글꼴이 없습니다.')
        self.large = ImageFont.truetype(str(FONT_FILE), 26)
        self.small = ImageFont.truetype(str(FONT_FILE), 17)

    def draw(self, preview, text, color, saved_name=None):
        import numpy as np
        from PIL import Image, ImageDraw
        banner = Image.new('RGB', (preview.shape[1], BANNER_HEIGHT), (25, 25, 25))
        draw = ImageDraw.Draw(banner)
        draw.text((15, 3), text, font=self.large, fill=color)
        draw.text((15, 43), f'SPACE: 준비 후 {RECORD_SECONDS:g}초 녹화 / Q 또는 ESC: 종료', font=self.small, fill=WHITE)
        if saved_name:
            draw.text((15, 76), '저장: ' + saved_name, font=self.small, fill=GREEN)
        visible = min(BANNER_HEIGHT, preview.shape[0])
        preview[:visible] = np.asarray(banner)[:visible, :, ::-1]


class ClipRecorder:
    """대기 → 준비 시간 → 5초 녹화 → 저장과 확인 → 대기 순서로 움직입니다."""

    def __init__(self, capture, banner, countdown, output, device):
        self.capture = capture
        self.countdown = countdown
        self.output = output
        self.device = device
        self.banner = banner
        self.state = READY
        self.deadline = self.started = self.notice_until = 0.0
        self.started_at = self.last_path = None
        self.frames, self.timestamps = [], []
        self.saved_count = 0

    def run(self):
        import cv2
        print('저장 폴더:', self.output.resolve())
        print(f'SPACE: 준비 {self.countdown:g}초 후 {RECORD_SECONDS:g}초 녹화 / Q 또는 ESC: 종료')
        print('상하좌우 반전 없이 저장합니다. 화면의 안내 글자는 영상에 저장하지 않습니다.')
        while True:
            ok, frame = self.capture.read()
            now = time.perf_counter()
            if not ok:
                raise RuntimeError('카메라 프레임을 읽을 수 없습니다. 다른 앱의 카메라 사용 여부를 확인하세요.')
            self._record(frame, now)
            cv2.imshow(WINDOW, self._preview(frame, now))
            key = pressed_key()
            if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                if self.state == RECORDING:
                    print('종료 요청으로 진행 중인 녹화는 저장하지 않았습니다.')
                return
            if key == ord(' ') and self.state == READY:
                self.state, self.deadline = COUNTDOWN, time.perf_counter() + self.countdown

    def _record(self, frame, now):
        if self.state == COUNTDOWN and now >= self.deadline:
            self.state, self.started = RECORDING, now
            self.started_at = datetime.now(timezone.utc).astimezone().isoformat()
            self.frames, self.timestamps = [], []
            print('녹화 시작', flush=True)
        if self.state != RECORDING:
            return
        if now - self.started < RECORD_SECONDS:
            self.frames.append(frame.copy())
            self.timestamps.append(now - self.started)
        else:
            self._save()

    def _save(self):
        """저장하고 확인하는 동안에는 녹화하지 않습니다."""
        print('녹화 종료. 파일 저장·재읽기 검사 중...', flush=True)
        path, metadata = save_clip(self.frames, self.timestamps, self.output, self.started_at, RECORD_SECONDS,
                                   self.device)
        self.frames, self.timestamps, self.state = [], [], READY
        self.saved_count += 1
        self.last_path, self.notice_until = path, time.perf_counter() + SAVED_NOTICE_SECONDS
        print('\n=== 녹화 저장 완료 ===')
        print('영상:', path.resolve())
        print('기록:', path.with_suffix('.json').resolve())
        print(f'길이: 약 {metadata["encoded_duration_seconds"]:.2f}초 / 프레임: {metadata["frames"]} '
              f'/ FPS: {metadata["encoded_fps"]:.2f}')
        print('저장 후 전체 프레임 재읽기: 통과')
        print('SPACE로 다음 영상을 촬영할 수 있습니다.', flush=True)

    def _status(self, now):
        if self.state == COUNTDOWN:
            return f'촬영 준비: {max(1, int(self.deadline - now) + 1)}초', YELLOW
        if self.state == RECORDING:
            return f'녹화 중: 남은 시간 {max(0, RECORD_SECONDS - (now - self.started)):.1f}초', RED
        return f'촬영 대기 / 저장 완료: {self.saved_count}개', GREEN

    def _preview(self, frame, now):
        preview, _ = fit(frame, *PREVIEW_SIZE)
        text, color = self._status(now)
        show_name = self.last_path and time.perf_counter() < self.notice_until
        self.banner.draw(preview, text, color, self.last_path.name if show_name else None)
        return preview


def record_clips(camera, countdown, output):
    """Q나 ESC를 누를 때까지, 스페이스바를 누를 때마다 영상 하나를 녹화합니다."""
    import cv2
    banner = Banner()  # 카메라를 켜기 전에 글꼴부터 확인합니다.
    message = '카메라를 열 수 없습니다. 다른 카메라 앱을 종료하고 Windows 카메라 권한을 확인하세요.'
    try:
        with opened(camera, message) as capture:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            ClipRecorder(capture, banner, countdown, output, camera).run()
    finally:
        cv2.destroyAllWindows()
