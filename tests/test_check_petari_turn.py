import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_petari_turn as turn  # noqa: E402

UP = np.array([0.0, 1.0, 0.0])


def level(angle):
    return np.array([math.cos(angle), 0.0, -math.sin(angle)])


def running(count, turning=True, walk=1.0, index=7):
    return dict(front=level(0.0), head=UP, side=UP, count=count, turning=turning, walk=walk, index=index)


class PetariTurnTest(unittest.TestCase):
    def step(self, prev, wish, moved=False):
        front, count = turn.predict(prev, level(wish), moved)
        return turn.angle(prev["front"], front), count

    def test_the_step_grows_over_fifteen_frames(self):
        for count in (0, 6, 14, 15):
            step, after = self.step(running(count), 1.0)
            expected = min(count + 1, 15)
            self.assertEqual(after, expected)
            self.assertAlmostEqual(step, 0.15 * math.sqrt(expected / 15), places=6)

    def test_a_stick_straight_behind_turns_him_to_his_left(self):
        front, count = turn.predict(running(9), level(math.pi), True)
        self.assertAlmostEqual(turn.angle(front, level(math.pi / 8)), 0.0, places=6)
        self.assertEqual(count, 0)

    def test_slow_and_gentle_runs_have_their_own_steps(self):
        self.assertAlmostEqual(self.step(running(15, walk=0.05), 1.0)[0], 0.9, places=6)
        self.assertAlmostEqual(self.step(running(15, index=3), 1.0)[0], 0.04, places=6)

    def test_a_small_angle_is_closed_at_once(self):
        self.assertAlmostEqual(self.step(running(3), 0.09)[0], 0.09, places=6)

    def test_the_count_starts_again_on_the_other_side_and_falls_at_rest(self):
        self.assertEqual(self.step(running(9), -1.0)[1], 0)
        self.assertEqual(self.step(running(9, turning=False), 1.0)[1], 8)
        step, after = self.step(running(0, turning=False), 1.0)
        self.assertEqual(after, 0)
        self.assertAlmostEqual(step, 0.0015, places=6)

    def test_the_state_words_of_the_two_games(self):
        for game, word in (("RMGE01", 8), ("SB4E01", 12)):
            data = bytearray(0xB00)
            struct.pack_into(">I", data, word, 1 << 30 | 1 << 28)
            struct.pack_into(">3f", data, 0x208, 0.0, 0.0, 1.0)
            struct.pack_into(">H", data, 0x3D4, 11)
            state = turn.state(np.frombuffer(bytes(data), np.uint8), game)
            self.assertTrue(state["ground"] and state["turning"] and not state["air"])
            self.assertEqual(state["count"], 11)
            self.assertEqual(state["front"].tolist(), [0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
