"""How a network's stick becomes the buttons of the DS game. No ROM or emulator needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dolphin_policies import POLE, SimulatorPolicy, Stick  # noqa: E402

AXES = np.eye(3)[[0, 2]]


def policy(digital=True):
    made = SimulatorPolicy.__new__(SimulatorPolicy)
    made.digital, made.stick = digital, Stick()
    return made


class DigitalPadTests(unittest.TestCase):
    def test_the_pad_is_read_with_the_camera_that_comes(self):
        from ds_live import coming_yaw

        self.assertEqual(coming_yaw(1000, None), 1000)
        self.assertEqual(coming_yaw(1000, 800), 1300)
        self.assertEqual(coming_yaw(100, 65436), 400)  # across the end of the circle
        self.assertEqual(coming_yaw(20000, 100), 20000)  # another view

    state = dict(stage="ttc", position=[0, 0, 0], gravity=[0, -1, 0], grounded=True, state="0x2107244",
                 camera=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_a_full_stick_holds_the_run_button_and_a_half_one_walks(self):
        for push, run in ((1.0, True), (0.5, False)):
            made = policy()
            keys = made.pressed(self.state, [push, 0], AXES)
            self.assertEqual(keys, ["d", "run"] if run else ["d"])
            # Three quarters is where `ds_pad` begins to hold Y.
            np.testing.assert_allclose(made.moved(self.state, keys, AXES), [1 if run else 0.5, 0], atol=1e-9)
        self.assertEqual(policy(False).pressed(self.state, [1, 0], AXES), ["d"])

    def test_on_a_pole_the_pad_itself_counts(self):
        state = dict(self.state, state=POLE, camera=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        for row, keys in (([0, 1], ["w"]), ([0, -0.5], ["s"]), ([0.7, 0.7], ["d", "w"]), ([0, 0], [])):
            made = policy()
            self.assertEqual(made.pressed(state, row, AXES), keys)
            moved = made.moved(state, keys, AXES)
            np.testing.assert_allclose(moved, np.sign(np.round(row, 1)) / max(1, np.hypot(*np.sign(row))), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
