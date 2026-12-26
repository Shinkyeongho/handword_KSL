"""손 배정 규칙: 시작하는 조건, 위치로 이어 가는 조건, 보류하는 조건."""
import unittest

import support  # noqa: F401  experiments 폴더를 import 경로에 넣습니다.
from ksl.hands.assignment import SEEDING, Limits, assign


def hand(name, x, score=.9, index=0):
    return {'detection_index': index, 'categories': [{'name': name, 'score': score}] if name else [],
            'landmarks': [[x, .5, 0.] for _ in range(21)]}


def run(*frames, version='v1', **options):
    """프레임마다 (상태, 배정한 손)을 돌려줍니다. frames는 (번호, 손 목록)입니다."""
    rows = [{'frame_number': number, 'detections': [{**item, 'detection_index': index}
                                                    for index, item in enumerate(hands)]} for number, hands in frames]
    return [(row['status'], ''.join(item['side'][0] for item in row['assignments']))
            for row in assign(rows, .75, version, **options)]


BOTH = [hand('Left', .3), hand('Right', .7)]


class Seeding(unittest.TestCase):
    def test_v1_waits_for_both_hands_and_v2_starts_with_one(self):
        self.assertEqual(run((1, [hand('Left', .3)])), [('await_two_distinct_labels', '')])
        self.assertEqual(run((1, [hand('Left', .3)]), version='v2'), [('partial_label_candidate', 'L')])
        for version in SEEDING:
            self.assertEqual(run((1, BOTH), version=version)[0][1], 'LR')

    def test_low_score_or_repeated_name_is_not_used(self):
        for hands in ([hand('Left', .3, .69), hand('Right', .7, .69)], [hand('Left', .3), hand('Left', .7)],
                      [hand('', .3), hand('', .7)]):
            for version in SEEDING:
                with self.subTest(hands=len(hands), version=version):
                    self.assertEqual(run((1, hands), version=version)[0][1], '')
        self.assertEqual(run((1, [hand('Left', .3, .69), hand('Right', .7)]), version='v2'),
                         [('partial_label_candidate', 'R')])

    def test_v2_does_not_follow_a_name_that_jumped(self):
        frames = (1, [hand('Left', .3)]), (2, [hand('Left', .56)]), (3, [hand('Left', .32)])
        self.assertEqual([sides for _, sides in run(*frames, version='v2')], ['L', '', 'L'])


class FollowPosition(unittest.TestCase):
    def test_position_wins_over_a_wrong_name(self):
        frames = (1, BOTH), (2, [hand('Right', .31), hand('Left', .69)])
        self.assertEqual(run(*frames)[1], ('position_candidate', 'LR'))

    def test_one_visible_hand_keeps_its_side(self):
        self.assertEqual(run((1, BOTH), (2, [hand('Left', .68)]))[1], ('position_candidate', 'R'))

    def test_far_or_ambiguous_hands_are_held(self):
        self.assertEqual(run((1, BOTH), (2, [hand('Left', .02)]))[1], ('distance_too_large', ''))
        self.assertEqual(run((1, BOTH), (2, [hand('Left', .5)]))[1], ('ambiguous_position', ''))

    def test_old_position_is_forgotten_after_the_gap(self):
        for number, status in ((6, 'position_candidate'), (7, 'await_two_distinct_labels')):
            with self.subTest(number=number):
                self.assertEqual(run((1, BOTH), (number, [hand('Left', .3)]))[1][0], status)

    def test_limits_can_be_changed(self):
        self.assertEqual(run((1, BOTH), (2, [hand('Left', .02)]), limits=Limits(max_distance=.3))[1][1], 'L')

    def test_invalid_coordinates(self):
        broken = hand('Left', .3)
        broken['landmarks'] = broken['landmarks'][:20]
        for hands in ([broken], [hand('Left', float('nan'))], [hand('Left', .3)] * 3):
            self.assertEqual(run((1, hands)), [('invalid_detection', '')])
        self.assertEqual(run((1, [])), [('no_detections', '')])


if __name__ == '__main__':
    unittest.main()
