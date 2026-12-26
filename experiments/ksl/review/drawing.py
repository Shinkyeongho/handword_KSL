"""화면에 관절, 연결선, 안내문을 그립니다. 색은 OpenCV의 BGR 순서입니다."""
from dataclasses import dataclass

from ..landmarks import HAND_EDGES

LEFT_COLOR = (255, 220, 0)
RIGHT_COLOR = (0, 180, 255)
POSE_COLOR = (80, 220, 80)
UNASSIGNED_COLOR = (180, 180, 180)
SIDE_COLORS = {'Left': LEFT_COLOR, 'Right': RIGHT_COLOR}
WHITE = (255, 255, 255)


@dataclass(frozen=True)
class Header:
    """영상 위에 덧붙이는 안내 영역의 크기와 글자 위치입니다."""
    height: int
    min_width: int
    first_line: int
    line_gap: int
    font_scale: float
    left: int = 10


def fit(image, max_width=960, max_height=640):
    """비율을 지키며 창 크기에 맞게 줄입니다. 원본보다 크게 만들지 않습니다."""
    import cv2
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    return cv2.resize(image, (round(width * scale), round(height * scale))), scale


def to_pixel(point, width, height, visible=True):
    """0~1로 저장된 x, y를 화면 위치로 바꿉니다. 없거나 화면 밖이면 None입니다."""
    x, y = point[0], point[1]
    if not visible or x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return round(float(x) * (width - 1)), round(float(y) * (height - 1))


def draw_edges(image, pixels, edges, color, offset=0):
    """양쪽 끝이 모두 보이는 연결선만 그립니다."""
    import cv2
    for start, end in edges:
        first, second = offset + start, offset + end
        if max(first, second) < len(pixels) and pixels[first] is not None and pixels[second] is not None:
            cv2.line(image, pixels[first], pixels[second], color, 2)


def draw_points(image, pixels, color):
    import cv2
    for pixel in pixels:
        if pixel is not None:
            cv2.circle(image, pixel, 3, color, -1)


def draw_hand(image, pixels, color):
    draw_edges(image, pixels, HAND_EDGES, color)
    draw_points(image, pixels, color)


def write_text(image, text, position, scale, color=WHITE, thickness=1):
    import cv2
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def with_header(image, lines, header):
    """영상 바깥 위쪽에 안내문을 붙입니다. 좌표가 가려지지 않게 하기 위한 자리입니다."""
    import numpy as np
    height, width = image.shape[:2]
    canvas = np.zeros((height + header.height, max(width, header.min_width), 3), dtype=np.uint8)
    canvas[header.height:, :width] = image
    for row, line in enumerate(lines):
        write_text(canvas, line, (header.left, header.first_line + header.line_gap * row), header.font_scale)
    return canvas


def draw_live_hand(frame, points):
    """카메라 화면에 바로 겹쳐 그리는 손입니다."""
    import cv2
    for start, end in HAND_EDGES:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)
