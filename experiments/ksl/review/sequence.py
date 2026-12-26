"""카메라로 기록한 손 좌표를 영상 없이 다시 재생합니다."""
import math
import time

from ..common.files import read_json
from ..landmarks import HAND_EDGES, HAND_JOINTS, SIDES
from .drawing import SIDE_COLORS, WHITE, write_text

SCHEMA = 'hand-sequence-1'
HEADER_HEIGHT = 100
MAX_SIZE = (960, 640)
WINDOW = 'Replay Coordinates - No Camera'


def load_sequence(path):
    """기록 파일의 시각이 증가하고 좌표가 모두 숫자인지 확인하며 읽습니다."""
    data = read_json(path)
    if data.get('schema_version') != SCHEMA:
        raise ValueError('지원하지 않는 파일 형식입니다. sequence_*.json 파일을 선택하세요.')
    frames = data.get('frames', [])
    if not frames:
        raise ValueError('저장된 프레임이 없습니다.')
    previous = -1.0
    for frame in frames:
        timestamp = frame['relative_ms']
        if not math.isfinite(timestamp) or timestamp <= previous:
            raise ValueError('프레임 시각이 올바르게 증가하지 않습니다.')
        previous = timestamp
        for side in SIDES:
            hand = frame['hands'][side]
            if hand['present'] and not _valid_landmarks(hand['landmarks']):
                raise ValueError('관절 좌표가 21개 x 3개 숫자 형식이 아닙니다.')
    return data


def _valid_landmarks(points):
    return len(points) == HAND_JOINTS and all(
        len(point) == 3 and all(math.isfinite(value) for value in point) for point in points)


class SequenceClock:
    """저장된 시각에 맞춰 보여 줄 프레임 번호를 정합니다."""

    def __init__(self, frames):
        self.frames = frames
        self.paused_at = None
        self.restart()

    @property
    def paused(self):
        return self.paused_at is not None

    def restart(self):
        self.index = 0
        self.origin = time.perf_counter() - self.frames[0]['relative_ms'] / 1000
        self.paused_at = None

    def toggle(self):
        if self.paused:
            self.origin += time.perf_counter() - self.paused_at
            self.paused_at = None
        else:
            self.paused_at = time.perf_counter()

    def advance(self):
        now = time.perf_counter()
        if self.paused:
            return
        elapsed_ms = (now - self.origin) * 1000
        while self.index + 1 < len(self.frames) and self.frames[self.index + 1]['relative_ms'] <= elapsed_ms:
            self.index += 1

    def status(self):
        if self.paused:
            return 'PAUSED'
        return 'END - R to replay' if self.index == len(self.frames) - 1 else 'PLAYING'


def _draw_frame(frame, width, height):
    """검은 화면에 손을 그립니다. 영상이 없으므로 화면 밖의 점은 잘려서 보이지 않습니다."""
    import cv2
    import numpy as np
    canvas = np.zeros((height + HEADER_HEIGHT, width, 3), dtype=np.uint8)
    panel = canvas[HEADER_HEIGHT:]
    for side, color in SIDE_COLORS.items():
        hand = frame['hands'][side]
        if not hand['present']:
            continue
        points = [(round(x * width), round(y * height)) for x, y, z in hand['landmarks']]
        for start, end in HAND_EDGES:
            cv2.line(panel, points[start], points[end], color, 2)
        for point in points:
            cv2.circle(panel, point, 4, color, -1)
        write_text(panel, side, (points[0][0] + 8, points[0][1] - 8), 0.55, color, 2)
    return canvas


def _lines(clock, frame):
    left, right = ('present' if frame['hands'][side]['present'] else 'missing' for side in SIDES)
    return [f"{clock.status()} | Frame {clock.index + 1}/{len(clock.frames)} | {frame['relative_ms'] / 1000:.2f}s",
            'SPACE: pause/resume | R: restart | Q: quit', f'Left: {left} | Right: {right}']


def replay(data):
    """Q나 ESC를 누를 때까지 재생합니다."""
    import cv2
    source_width, source_height = data['image']['width'], data['image']['height']
    scale = min(MAX_SIZE[0] / source_width, MAX_SIZE[1] / source_height)
    width, height = max(1, round(source_width * scale)), max(1, round(source_height * scale))
    clock = SequenceClock(data['frames'])
    try:
        while True:
            clock.advance()
            frame = clock.frames[clock.index]
            canvas = _draw_frame(frame, width, height)
            for row, text in enumerate(_lines(clock, frame)):
                write_text(canvas, text, (10, 24 + row * 28), 0.55, WHITE)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                return
            if key in (ord('r'), ord('R')):
                clock.restart()
            elif key == ord(' '):
                clock.toggle()
    finally:
        cv2.destroyAllWindows()
