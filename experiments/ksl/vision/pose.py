"""손 검출과 같은 영상에서 상체 관절 17개를 읽습니다."""
from dataclasses import dataclass

from ..landmarks import POSE_JOINTS, finite_joints
from .detectors import pose_detector, to_mediapipe
from .video import frame_time_ms, read_frames

PROGRESS_FRAMES = 30


@dataclass(frozen=True)
class PoseMessages:
    """명령마다 다른 안내 문구입니다. {count}는 읽은 프레임, {total}은 손 결과의 프레임입니다."""
    too_many: str
    time_differs: str
    too_few_joints: str
    progress: str
    count_differs: str


DEFAULT_MESSAGES = PoseMessages(
    too_many='손 좌표보다 영상 프레임이 많습니다.', time_differs='손·상체 시각 불일치',
    too_few_joints='상체 관절 수 부족', progress='상체 처리: {count}/{total}프레임',
    count_differs='손·상체 프레임 수 불일치')


def _number_or_nan(value):
    return value if value is not None else float('nan')


class PoseReader:
    """검출기를 밖에서 받아 영상 전체의 상체 좌표를 배열로 만듭니다."""

    def __init__(self, model_bytes, messages=DEFAULT_MESSAGES, make_detector=pose_detector):
        self.model_bytes = model_bytes
        self.messages = messages
        self.make_detector = make_detector

    def read(self, capture, raw_frames, fps):
        """raw_frames와 프레임 수·시각이 같은지 확인하며 points, visibility, presence를 돌려줍니다."""
        import numpy as np
        total = len(raw_frames)
        arrays = {'points': np.full((total, POSE_JOINTS, 3), np.nan, dtype=np.float32),
                  'visibility': np.full((total, POSE_JOINTS), np.nan, dtype=np.float32),
                  'presence': np.full((total, POSE_JOINTS), np.nan, dtype=np.float32)}
        count = 0
        with self.make_detector(self.model_bytes) as detector:
            for frame in read_frames(capture):
                if count >= total:
                    raise ValueError(self.messages.too_many)
                timestamp = frame_time_ms(count, fps)
                if raw_frames[count]['timestamp_ms'] != timestamp:
                    raise ValueError(self.messages.time_differs)
                self._store(arrays, count, detector.detect_for_video(to_mediapipe(frame), timestamp))
                count += 1
                if count % PROGRESS_FRAMES == 0:
                    print(self.messages.progress.format(count=count, total=total), flush=True)
        if count != total:
            raise ValueError(self.messages.count_differs.format(count=count, total=total))
        return arrays

    def _store(self, arrays, index, result):
        if not result.pose_landmarks:
            return
        points = result.pose_landmarks[0][:POSE_JOINTS]
        if len(points) != POSE_JOINTS:
            raise ValueError(self.messages.too_few_joints)
        arrays['points'][index] = [[p.x, p.y, p.z] for p in points]
        arrays['visibility'][index] = [_number_or_nan(p.visibility) for p in points]
        arrays['presence'][index] = [_number_or_nan(p.presence) for p in points]


def drop_partial_joints(points):
    """좌표가 일부만 유한한 관절은 세 값 모두 NaN으로 바꿉니다."""
    import numpy as np
    points[~finite_joints(points)] = np.nan
    return points
