"""영상을 한 프레임씩 넘겨 보는 창의 공통 동작입니다.

재생·정지, 앞뒤 이동, 닫기는 여기서 처리하고, 무엇을 그릴지는 VideoView를 이어받은 클래스가 정합니다.
"""
from dataclasses import dataclass

from .drawing import with_header

IDLE_WAIT_MS = 30
QUIT_KEYS = (ord('q'), 27)


@dataclass
class PlayerState:
    index: int = 0
    playing: bool = False
    overlay: bool = True

    def move(self, index):
        """지정한 프레임으로 옮기고 재생을 멈춥니다."""
        self.index, self.playing = index, False


class VideoView:
    """재생 창 한 종류의 내용입니다. draw와 lines는 반드시 채우고, 나머지는 필요할 때 바꿉니다."""
    window = 'Review'
    header = None
    sequential = False      # 바로 다음 프레임이면 이동 명령 없이 이어서 읽습니다.
    stop_on_last = False    # 마지막 프레임에 닿는 순간 정지로 바꿉니다.
    seek_error = '프레임 이동을 지원하지 않습니다.'

    def __init__(self, count, fps):
        self.count = count
        self.fps = fps

    def source_frame(self, index):
        """창의 순서에 해당하는 원본 영상의 프레임 번호입니다."""
        return index

    def read_error(self, index):
        return f'{index + 1}프레임 읽기 실패'

    def wait_ms(self, state):
        return max(1, round(1000 / self.fps)) if state.playing else IDLE_WAIT_MS

    def draw(self, frame, state):
        raise NotImplementedError

    def lines(self, state):
        raise NotImplementedError

    def press(self, key, state):
        """창마다 다른 추가 키입니다. 처리했으면 참을 돌려줍니다."""
        return False


class FrameReader:
    """같은 프레임을 다시 읽지 않도록 마지막 프레임을 기억합니다."""

    def __init__(self, capture, view):
        self.capture = capture
        self.view = view
        self.index = -1
        self.frame = None

    def read(self, index):
        import cv2
        if index == self.index:
            return self.frame
        follows = self.view.sequential and self.frame is not None and index == self.index + 1
        if not follows and not self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.view.source_frame(index)):
            raise RuntimeError(self.view.seek_error)
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError(self.view.read_error(index))
        self.index, self.frame = index, frame
        return frame


def _advance(view, state):
    last = view.count - 1
    if state.index >= last:
        state.playing = False
    else:
        state.index += 1
        state.playing = not (view.stop_on_last and state.index == last)


def _handle_key(key, view, state):
    if key == ord(' '):
        state.playing = not state.playing
    elif key in (ord('a'), ord('d')):
        state.move(max(0, min(view.count - 1, state.index + (1 if key == ord('d') else -1))))
    elif not view.press(key, state) and state.playing:
        _advance(view, state)


def play(capture, view, start=0):
    """Q나 ESC를 누르거나 창을 닫을 때까지 보여 줍니다."""
    import cv2
    state = PlayerState(start)
    reader = FrameReader(capture, view)
    try:
        while True:
            image = view.draw(reader.read(state.index), state)
            cv2.imshow(view.window, with_header(image, view.lines(state), view.header))
            key = cv2.waitKey(view.wait_ms(state)) & 0xFF
            if key in QUIT_KEYS or cv2.getWindowProperty(view.window, cv2.WND_PROP_VISIBLE) < 1:
                return
            _handle_key(key, view, state)
    finally:
        cv2.destroyAllWindows()
