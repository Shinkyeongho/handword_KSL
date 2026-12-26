"""원시 손 검출과 좌우 배정 결과를 영상 위에 보여 줍니다."""
from ..common.folders import resolve_saved_path
from ..vision.video import opened
from .drawing import (LEFT_COLOR, RIGHT_COLOR, SIDE_COLORS, UNASSIGNED_COLOR, Header, draw_hand, fit, to_pixel,
                      write_text)
from .player import VideoView, play


def _hand_pixels(image, landmarks):
    height, width = image.shape[:2]
    return [to_pixel(point, width, height) for point in landmarks]


class RawHandsView(VideoView):
    """검출 순서(D0, D1)를 색으로 보여 줍니다. 순서는 사람의 왼손·오른손이 아닙니다."""
    window = 'Raw hand review - indices are NOT identities'
    header = Header(150, 800, 24, 28, 0.5)
    sequential = True
    stop_on_last = True

    def __init__(self, saved):
        super().__init__(len(saved['frames']), saved['fps'])
        self.frames = saved['frames']

    def draw(self, frame, state):
        image, _ = fit(frame)
        for detection in self.frames[state.index]['detections']:
            number = detection['detection_index']
            color = LEFT_COLOR if number == 0 else RIGHT_COLOR
            pixels = _hand_pixels(image, detection['landmarks'])
            draw_hand(image, pixels, color)
            if pixels and pixels[0] is not None:
                write_text(image, f'D{number}', pixels[0], 0.7, color, 2)
        return image

    def lines(self, state):
        frame = self.frames[state.index]
        return [f'{"PLAY" if state.playing else "PAUSE"} | Frame {state.index + 1}/{self.count} '
                f'| raw detections: {len(frame["detections"])}',
                ' | '.join(self._describe(d) for d in frame['detections']) or 'No hand detections',
                'D0 cyan / D1 orange: indices may switch between frames',
                'SPACE: play/pause | A/D: step | R: first | Q: quit',
                'C: next duplicate-label frame | N: next zero-detection frame']

    @staticmethod
    def _describe(detection):
        category = detection['categories'][0] if detection['categories'] else None
        text = f"{category['name']} ({category['score']})" if category else 'no label'
        return f'D{detection["detection_index"]}: {text}'

    def press(self, key, state):
        if key == ord('r'):
            state.move(0)
        elif key in (ord('c'), ord('n')):
            wanted = (lambda f: bool(f['duplicate_labels'])) if key == ord('c') else (lambda f: not f['detections'])
            matches = [index for index, frame in enumerate(self.frames) if wanted(frame)]
            if not matches:
                print('해당 프레임이 없습니다.')
            state.move(next_after(matches, state.index))
        else:
            return False
        return True


def next_after(starts, index):
    """현재 위치 다음의 시작 번호를 고르고, 없으면 처음으로 돌아갑니다. 목록이 비면 그대로 둡니다."""
    return next((start for start in starts if start > index), starts[0] if starts else index)


class AssignmentView(VideoView):
    """왼손·오른손 배정 후보와 보류한 손을 보여 줍니다."""
    window = 'Hand assignment PILOT - labels are candidates'
    header = Header(100, 960, 25, 28, 0.55)
    stop_on_last = True
    seek_error = '프레임 이동 실패'

    def __init__(self, saved, rows):
        super().__init__(len(rows), saved['fps'])
        self.frames = saved['frames']
        self.rows = rows

    def read_error(self, index):
        return '영상 읽기 실패'

    def draw(self, frame, state):
        image, _ = fit(frame)
        sides = {a['detection_index']: a['side'] for a in self.rows[state.index]['assignments']}
        for detection in self.frames[state.index]['detections']:
            number = detection['detection_index']
            side = sides.get(number, 'Unassigned')
            color = SIDE_COLORS.get(side, UNASSIGNED_COLOR)
            pixels = _hand_pixels(image, detection['landmarks'])
            draw_hand(image, pixels, color)
            if pixels[0] is not None:
                write_text(image, f'{side} / raw D{number}', pixels[0], 0.5, color)
        return image

    def lines(self, state):
        return [f'Frame {state.index + 1}/{self.count} | {self.rows[state.index]["status"]}',
                'Candidate Left: cyan | Right: orange | Unassigned: gray',
                'SPACE: play/pause | A/D: step | Q: quit. No gap filling.']


def review_raw_hands(video, saved, start):
    """start는 1부터 세는 프레임 번호입니다."""
    if not 1 <= start <= len(saved['frames']):
        raise ValueError('시작 프레임이 영상 범위를 벗어납니다.')
    with opened(video, '원본 영상을 다시 열 수 없습니다.') as capture:
        play(capture, RawHandsView(saved), start - 1)


def review_assignments(saved, rows, start):
    with opened(resolve_saved_path(saved['source_video'])) as capture:
        if not 0 <= start - 1 < len(rows):
            raise ValueError('시작 프레임 범위를 확인하세요.')
        play(capture, AssignmentView(saved, rows), start - 1)
