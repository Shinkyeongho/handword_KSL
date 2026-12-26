"""저장한 59개 관절 좌표를 원본 영상 위에 보여 줍니다."""
from ..common.arrays import load_arrays
from ..common.files import read_json, sha256_file
from ..landmarks import (HAND_EDGES, JOINTS, LEFT_HAND, POSE, POSE_EDGES, POSE_SHOULDERS, RIGHT_HAND, finite_joints,
                         present_hands)
from .drawing import (LEFT_COLOR, POSE_COLOR, RIGHT_COLOR, Header, draw_edges, draw_points, fit, to_pixel, write_text)
from .hands import next_after
from .player import VideoView

ASSIGNED_SCHEMA = 'mediapipe177-assigned-pilot-v1'
SHOULDER_NAMES = [(11, 'L shoulder'), (12, 'R shoulder'), (13, 'L elbow'), (14, 'R elbow'),
                  (15, 'L wrist'), (16, 'R wrist')]


class CoordinatesView(VideoView):
    """59개 관절을 세 무리(상체, 왼손, 오른손)로 나눠 그리는 창의 공통 부분입니다."""
    pose_color = POSE_COLOR

    def __init__(self, points, valid, fps):
        super().__init__(len(points), fps)
        self.points = points
        self.valid = valid

    @property
    def groups(self):
        return [(POSE, POSE_EDGES, self.pose_color), (LEFT_HAND, HAND_EDGES, LEFT_COLOR),
                (RIGHT_HAND, HAND_EDGES, RIGHT_COLOR)]

    def draw_joints(self, image, index):
        """관절과 연결선을 그리고, 관절별 화면 위치를 돌려줍니다."""
        height, width = image.shape[:2]
        pixels = [to_pixel(point, width, height, visible)
                  for point, visible in zip(self.points[index], self.valid[index])]
        self.paint(image, pixels)
        return pixels

    def paint(self, image, pixels):
        for joints, edges, color in self.groups:
            draw_edges(image, pixels, edges, color, joints.start)
            draw_points(image, pixels[joints], color)


class AssignedCoordinatesView(CoordinatesView):
    """좌우를 배정해 저장한 177개 좌표와 단어 구간을 보여 줍니다."""
    window = 'Saved MediaPipe177 - hands and upper body'
    header = Header(115, 960, 23, 27, 0.53)
    stop_on_last = True
    seek_error = '프레임 이동 실패'
    pose_color = (60, 220, 60)

    def __init__(self, data, fps, word_start):
        super().__init__(data['coordinates'].reshape(-1, JOINTS, 3), data['landmark_valid'], fps)
        self.data = data
        self.word_start = word_start

    def source_frame(self, index):
        return int(self.data['source_frame_indices'][index])

    def read_error(self, index):
        return '프레임 읽기 실패'

    def draw(self, frame, state):
        image, _ = fit(frame)
        if state.overlay:
            pixels = self.draw_joints(image, state.index)
            for joint, name in SHOULDER_NAMES:
                pixel = pixels[POSE.start + joint]
                if pixel is not None:
                    write_text(image, name, pixel, 0.42, self.pose_color)
        return image

    def paint(self, image, pixels):
        """점이 선에 가려지지 않게 선을 모두 그린 뒤 점을 그립니다."""
        for joints, edges, color in self.groups:
            draw_edges(image, pixels, edges, color, joints.start)
        for joints, _, color in sorted(self.groups, key=lambda group: group[0].start):
            draw_points(image, pixels[joints], color)

    def lines(self, state):
        left, right = self.data['pose_visibility'][state.index, POSE_SHOULDERS]
        place = 'WORD' if self.data['word_interval_mask'][state.index] else 'OUTSIDE WORD'
        return [f'Frame {state.index + 1}/{self.count} | {place} | {"PLAY" if state.playing else "PAUSE"}',
                f'Shoulder visibility L/R: {left:.3f} / {right:.3f} (not localization accuracy)',
                'SPACE: play/pause | A/D: step | O: overlay | R: word start | Q: quit',
                'Saved coordinates only. No gap filling or new inference.']

    def press(self, key, state):
        if key == ord('o'):
            state.overlay = not state.overlay
        elif key == ord('r'):
            state.move(self.word_start)
        else:
            return False
        return True


class DetectedCoordinatesView(CoordinatesView):
    """MediaPipe가 분류한 좌우 그대로 저장한 좌표에서 미검출 구간을 찾아 봅니다."""
    window = 'KSL coordinate review'
    header = Header(125, 720, 25, 28, 0.52)
    sequential = True
    seek_error = '이 영상의 프레임 이동을 지원하지 않습니다.'

    def __init__(self, points, valid, times, fps):
        super().__init__(points, valid, fps)
        self.times = times
        self.left, self.right = present_hands(valid)

    @property
    def missing_either(self):
        return ~self.left | ~self.right

    @property
    def missing_both(self):
        return ~self.left & ~self.right

    def read_error(self, index):
        return f'{index + 1}번째 프레임을 읽지 못했습니다.'

    def draw(self, frame, state):
        image, _ = fit(frame)
        self.draw_joints(image, state.index)
        return image

    def lines(self, state):
        left, right = ('present' if flags[state.index] else 'MISSING' for flags in (self.left, self.right))
        return [f'{"PLAY" if state.playing else "PAUSE"} | Frame {state.index + 1}/{self.count} '
                f'| {self.times[state.index]:.3f}s',
                f'Left(cyan): {left} | Right(orange): {right}',
                'SPACE: play/pause | A/D: step | R: restart | Q: quit',
                'N: next missing-hand interval | B: next both-missing interval']

    def press(self, key, state):
        if key == ord('r'):
            state.move(0)
        elif key in (ord('n'), ord('b')):
            starts = [start for start, _ in ranges(self.missing_either if key == ord('n') else self.missing_both)]
            if not starts:
                print('해당 미검출 구간이 없습니다.')
            state.move(next_after(starts, state.index))
        else:
            return False
        return True


def ranges(flags):
    """참이 이어지는 구간을 (처음, 끝) 번호로 묶습니다."""
    result, start = [], None
    for index, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            result.append((start, index - 1))
            start = None
    return result


def load_assigned(path):
    """좌우를 배정한 좌표 파일을 읽고, 저장한 뒤 바뀌지 않았는지 확인합니다."""
    import numpy as np
    meta = read_json(path.with_suffix('.json'))
    if meta.get('schema_version') != ASSIGNED_SCHEMA:
        raise ValueError('지원하지 않는 좌표 형식입니다.')
    if sha256_file(path) != meta['array_sha256']:
        raise ValueError('저장 후 좌표 파일이 변경됐습니다.')
    arrays = load_arrays(path)
    count = len(arrays['coordinates'])
    if arrays['coordinates'].shape != (count, JOINTS * 3) or arrays['landmark_valid'].shape != (count, JOINTS):
        raise ValueError('좌표 또는 마스크 크기가 다릅니다.')
    if not np.array_equal(arrays['landmark_valid'], finite_joints(arrays['coordinates'].reshape(count, JOINTS, 3))):
        raise ValueError('좌표와 마스크가 다릅니다.')
    if not np.array_equal(arrays['source_frame_indices'], np.arange(count)):
        raise ValueError('전체 원본 프레임 순서가 아닙니다.')
    return meta, arrays


def load_detected(path):
    """MediaPipe가 분류한 좌우 그대로 저장한 좌표를 읽습니다."""
    import numpy as np
    meta = read_json(path.with_suffix('.json'))
    arrays = load_arrays(path)
    coordinates, valid, times = (arrays[name] for name in ('coordinates', 'landmark_valid', 'timestamps_seconds'))
    count = len(coordinates)
    if not count or coordinates.shape != (count, JOINTS * 3) or valid.shape != (count, JOINTS) \
            or times.shape != (count,):
        raise ValueError('배열 크기가 예상한 원시 좌표 형식과 다릅니다.')
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('프레임 시각이 올바르지 않습니다.')
    points = coordinates.reshape(count, JOINTS, 3)
    if not np.array_equal(valid, finite_joints(points)):
        raise ValueError('좌표와 검출 마스크가 일치하지 않습니다.')
    return meta, points, valid, times
