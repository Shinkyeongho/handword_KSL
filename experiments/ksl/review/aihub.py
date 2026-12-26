"""AI Hub가 제공한 2D 좌표를 같은 이름의 원본 영상 위에 보여 줍니다."""
from ..datasets.aihub_keypoints import FIELDS_2D
from .drawing import LEFT_COLOR, POSE_COLOR, RIGHT_COLOR, Header, draw_hand, draw_points, fit
from .player import VideoView

FIELD_COLORS = dict(zip(FIELDS_2D, (LEFT_COLOR, RIGHT_COLOR, POSE_COLOR)))


class AihubView(VideoView):
    """원본 픽셀 좌표를 화면 크기에 맞춰 그립니다. 신뢰도 0과 영상 밖의 점은 그리지 않습니다."""
    window = 'AI Hub video + supplied 2D keypoints'
    header = Header(125, 800, 24, 28, 0.52)
    sequential = True

    def __init__(self, frames, fps):
        super().__init__(len(frames), fps)
        self.frames = frames
        self.outside = 0

    def read_error(self, index):
        return f'{index + 1}프레임을 읽지 못했습니다.'

    def draw(self, frame, state):
        height, width = frame.shape[:2]
        image, scale = fit(frame)
        self.outside = 0
        for field, count in FIELDS_2D.items():
            pixels = self._pixels(self.frames[state.index][field], count, width, height, scale)
            if not state.overlay:
                continue
            draw = draw_hand if field.startswith('hand_') else draw_points
            draw(image, pixels, FIELD_COLORS[field])
        return image

    def _pixels(self, values, count, width, height, scale):
        import numpy as np
        pixels = []
        for x, y, confidence in np.asarray(values, dtype=float).reshape(count, 3):
            inside = 0 <= x < width and 0 <= y < height
            if confidence > 0 and not inside:
                self.outside += 1
            pixels.append((round(x * scale), round(y * scale)) if confidence > 0 and inside else None)
        return pixels

    def lines(self, state):
        return [f'{"PLAY" if state.playing else "PAUSE"} | Frame {state.index + 1}/{self.count} '
                f'| video time {state.index / self.fps:.3f}s',
                'Supplied Left: cyan | Right: orange | Pose: green dots',
                f'Overlay: {"ON" if state.overlay else "OFF"} | XY outside source image: {self.outside}',
                'SPACE: play/pause | A/D: step | O: overlay | R: first | Q: quit']

    def press(self, key, state):
        if key == ord('o'):
            state.overlay = not state.overlay
        elif key == ord('r'):
            state.move(0)
        else:
            return False
        return True
