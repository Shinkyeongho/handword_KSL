"""학습에 넣은 30프레임을 원래 좌표로 되돌려, 원본 좌표와 나란히 보여 줍니다."""
from ..landmarks import HAND_EDGES, HAND_JOINTS
from .drawing import LEFT_COLOR, POSE_COLOR, RIGHT_COLOR, Header, draw_edges, fit
from .player import IDLE_WAIT_MS, VideoView

PANEL_SIZE = (600, 430)
PANEL_LEFTS = (10, 630)
CANVAS_WIDTH = 1240


class ModelInputView(VideoView):
    """왼쪽은 원본 좌표, 오른쪽은 모델 입력에서 되돌린 좌표입니다."""
    window = 'Raw keypoints vs saved model input'
    header = Header(175, CANVAS_WIDTH, 25, 29, 0.52, left=12)
    seek_error = '선택한 프레임으로 이동할 수 없습니다.'

    def __init__(self, audit, fps):
        super().__init__(len(audit.frame_ids), fps)
        self.audit = audit

    def source_frame(self, index):
        return int(self.audit.frame_ids[index])

    def read_error(self, index):
        return f'원본 {self.source_frame(index) + 1}프레임 읽기 실패'

    def wait_ms(self, state):
        """선택한 프레임 사이의 실제 시간만큼 기다립니다."""
        times = self.audit.times
        if not state.playing or state.index >= self.count - 1:
            return IDLE_WAIT_MS
        return max(1, round((times[state.index + 1] - times[state.index]) * 1000))

    def draw(self, frame, state):
        import numpy as np
        view, scale = fit(frame, *PANEL_SIZE)
        height, width = view.shape[:2]
        canvas = np.zeros((height, CANVAS_WIDTH, 3), dtype=np.uint8)
        panels = ((self.audit.original, LEFT_COLOR), (self.audit.restored, RIGHT_COLOR))
        for left, (coordinates, color) in zip(PANEL_LEFTS, panels):
            panel = view.copy()
            if state.overlay:
                pixels = self._pixels(coordinates[state.index], state.index, frame.shape, scale)
                self._draw_joints(panel, pixels, color)
            canvas[:, left:left + width] = panel
        return canvas

    def _pixels(self, points, index, shape, scale):
        import numpy as np
        pixels = []
        for visible, (x, y) in zip(self.audit.mask[index], points):
            shown = visible and np.isfinite([x, y]).all() and 0 <= x < shape[1] and 0 <= y < shape[0]
            pixels.append((round(float(x) * scale), round(float(y) * scale)) if shown else None)
        return pixels

    @staticmethod
    def _draw_joints(panel, pixels, color):
        import cv2
        for offset in (0, HAND_JOINTS):
            draw_edges(panel, pixels, HAND_EDGES, color, offset)
        for joint, pixel in enumerate(pixels):
            if pixel is not None:
                cv2.circle(panel, pixel, 3, color if joint < 2 * HAND_JOINTS else POSE_COLOR, -1)

    def lines(self, state):
        difference = self.audit.report['max_roundtrip_difference_pixels']
        return [f'{"PLAY" if state.playing else "PAUSE"} | Model step {state.index + 1}/{self.count} '
                f'| Source frame {self.source_frame(state.index) + 1} (1-based) '
                f'| {self.audit.times[state.index]:.3f}s',
                'LEFT: source XY (cyan) | RIGHT: restored saved model XY (orange)',
                f'Round-trip max difference: {difference:.6f} px | Same source frame on both sides',
                'SPACE: play/pause | A/D: previous/next model step | O: overlay | R: first | Q: quit',
                'Only selected 30 steps are shown; absent source intervals are not filled by this viewer.']

    def press(self, key, state):
        if key == ord('o'):
            state.overlay = not state.overlay
        elif key == ord('r'):
            state.move(0)
        else:
            return False
        return True
