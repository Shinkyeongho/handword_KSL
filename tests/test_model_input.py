"""관절 좌표에서 모델 입력 (30, 177)을 만드는 순서의 시험입니다. 답을 손으로 계산할 수 있는 좌표를 씁니다."""
import unittest

import support  # noqa: F401
import numpy as np

from ksl.features.model_input import make_features, unavailable_counts
from ksl.features.normalize import normalize
from ksl.vision.video import VideoInfo

FRAMES, FPS, WIDTH, HEIGHT = 60, 30, 640, 480
LEFT_SHOULDER, RIGHT_SHOULDER = 53, 54


def still_body():
    """어깨너비가 64픽셀이고 손이 움직이지 않는 사람입니다."""
    points = np.full((FRAMES, 59, 3), .5)
    points[:, LEFT_SHOULDER, 0], points[:, RIGHT_SHOULDER, 0] = .45, .55
    return points, np.ones((FRAMES, 17))


class ModelInput(unittest.TestCase):
    info = VideoInfo(FPS, FRAMES, WIDTH, HEIGHT)

    def test_start_is_included_and_end_is_not(self):
        """10~40번째 프레임을 쓰라는 요청이면 마지막 시각은 41번째 프레임의 시각이고, 그 프레임은 쓰지 않습니다."""
        points, visibility = still_body()
        features, selected, quality = make_features(points, visibility, self.info, 9 / FPS, 40 / FPS)
        self.assertEqual(features.shape, (30, 177))
        self.assertEqual(quality['interval_frames'], 31)
        self.assertEqual(selected['source_frame_indices'][[0, -1]].tolist(), [9, 39])

    def test_each_hand_is_counted_separately(self):
        points, visibility = still_body()
        points[:3, 0] = np.nan
        points[:5, 21:42] = np.nan
        _, selected, quality = make_features(points, visibility, self.info, 0, 30 / FPS)
        self.assertEqual((quality['left_hand_unavailable'], quality['right_hand_unavailable']), (3, 5))
        self.assertEqual(unavailable_counts(selected['joint_mask']), {
            'left_hand_unavailable': 3, 'right_hand_unavailable': 5, 'both_hands_unavailable': 0})

    def test_coordinates_come_first_and_masks_after(self):
        points, visibility = still_body()
        points[:, 0, 0] = .6
        points[:, 1] = np.nan
        features, _, _ = make_features(points, visibility, self.info, 0, 1)
        self.assertTrue(np.allclose(features[:, :2], [1, 0]))
        self.assertTrue((features[:, 2:4] == 0).all())
        self.assertTrue((features[:, 118:120] == [1, 0]).all())


class Shoulders(unittest.TestCase):
    def usable(self, points, visibility):
        valid = np.isfinite(points).all(axis=2)
        return normalize(points, valid, visibility, WIDTH, HEIGHT)[0]['normalizable_frame'][:2].tolist()

    def test_too_narrow(self):
        """어깨너비가 1픽셀보다 좁으면 나눌 기준으로 쓰지 않습니다."""
        points, visibility = still_body()
        points[0, LEFT_SHOULDER, 0], points[0, RIGHT_SHOULDER, 0] = .5, .501
        self.assertEqual(self.usable(points, visibility), [False, True])

    def test_one_hidden_shoulder(self):
        points, visibility = still_body()
        visibility[0, 12] = .49
        visibility[1, 12] = .5
        self.assertEqual(self.usable(points, visibility), [False, True])


if __name__ == '__main__':
    unittest.main()
