"""The player moved through a level by Super Mario 64 DS's own collision (`player_physics.ds_body`)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl.env import BatchEnv, NativeError, _bind, _find_library

try:
    READY = hasattr(_bind(_find_library(None)), "mrl_follow_ds")
except (NativeError, OSError):
    READY = False

UNITS = 4096  # fx32
FALL, WAIT, JUMP = 9, 0, 5
NORTH = (0.0, 1.0)


def level(**physics):
    side = 60.0
    return {"schema_version": 1, "id": "ds_body_lab", "name": "DS body lab", "game": "Super Mario 64 DS",
            "physics_profile": "mario64_ds", "spawn": {"position": [0, 0.5, 0], "yaw": 0},
            "bounds": {"min": [-side, -20, -side], "max": [side, 90, side]}, "max_steps": 5000,
            "player_physics": {"ds_motion": True, "ds_body": True, "ds_pad": True, **physics},
            "meshes": [{"id": "floor", "vertices": [[-side, 0, -side], [side, 0, -side], [side, 0, side], [-side, 0, side]],
                        "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["FLOOR", "FLOOR"], "ds_depth": 0.6}]}


@unittest.skipUnless(READY, "needs a built native library that follows the DS game")
class GameBody(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def env(self, character="mario", **physics):
        path = self.folder / "lab.json"
        path.write_text(json.dumps(level(**physics)), encoding="utf8")
        env = BatchEnv(path, seed=0, character=character)
        self.addCleanup(env.close)
        env.reset(seed=0)
        for _ in range(20):
            self.press(env)
        return env

    @staticmethod
    def press(env, stick=(0.0, 0.0), jump=False, crouch=False):
        env.step(np.array([[*stick, float(jump), float(crouch), 0.0]], np.float32))
        return env.state(0)

    def drop(self, env, height, peak):
        """Hold him `height` units over the floor in a fall whose highest point was `peak` units."""
        player = [0] * 33
        player[1], player[7], player[8], player[9] = height * UNITS, -4 * UNITS, -75 * UNITS, FALL
        player[17], player[19], player[21] = 2, UNITS, 0
        player[30] = peak * UNITS
        env.follow_ds(player)
        while not self.press(env)["grounded"]:
            pass
        return self.press(env)  # His state sees the floor on the control after it stopped him.

    def test_it_needs_the_ported_movement(self):
        with self.assertRaises(NativeError):
            self.env(ds_motion=False)

    def test_a_jump_pressed_with_the_pad_from_rest_is_lost(self):
        env = self.env()
        self.assertTrue(self.press(env, NORTH, jump=True)["grounded"])
        self.assertTrue(self.press(env, NORTH, jump=True)["grounded"])
        self.press(env, NORTH)
        self.assertFalse(self.press(env, NORTH, jump=True)["grounded"])
        still = self.env()
        self.assertFalse(self.press(still, jump=True)["grounded"])

    def test_the_pad_walks_and_runs(self):
        speeds = []
        for length in (0.5, 1.0):
            env = self.env()
            for _ in range(90):
                state = self.press(env, (0.0, length))
            speeds.append(np.linalg.norm(state["velocity"]) / 0.3)
        self.assertGreater(speeds[1], speeds[0] * 1.5)

    def test_a_long_fall_costs_health_and_a_longer_one_knocks_him_down(self):
        env = self.env()
        full = env.state(0)["health"]
        self.assertEqual(self.drop(env, 200, 1100)["health"], full)
        self.assertEqual(self.drop(env, 200, 1200)["health"], full - 2)
        self.assertEqual(self.drop(env, 200, 3100)["health"], full - 6)
        for _ in range(3):
            state = self.press(env, NORTH, jump=True)
        self.assertLess(np.linalg.norm(np.array(state["velocity"])[[0, 2]]), 0.31, "he can still move")

    def second_jump(self, character, kick):
        """The rise of a jump right after the landing of another, in units per control."""
        env = self.env(character)
        self.press(env, NORTH)
        for _ in range(4):
            self.press(env, NORTH)
        state = self.press(env, NORTH, jump=True)
        while state["velocity"][1] > 0:
            state = self.press(env, NORTH, jump=True)
        for _ in range(3):
            state = self.press(env, NORTH, jump=kick)
        while not state["grounded"]:
            state = self.press(env, NORTH)
        while state["grounded"]:
            state = self.press(env, NORTH, jump=True)
            jumped = state["velocity"][1] / 0.3
            if state["grounded"]:
                state = self.press(env, NORTH)
        return jumped

    def test_letting_go_of_luigis_scuttle_ends_the_combo(self):
        self.assertGreater(self.second_jump("luigi", kick=False), self.second_jump("luigi", kick=True) + 5)
        self.assertAlmostEqual(self.second_jump("mario", kick=False), self.second_jump("mario", kick=True), delta=1)

    def test_following_puts_him_exactly_there(self):
        env = self.env()
        player = [0] * 33
        player[0], player[1], player[2] = 123 * UNITS, 300 * UNITS, -45 * UNITS
        player[7], player[8], player[9], player[21], player[30] = -4 * UNITS, -75 * UNITS, JUMP, 0, -2 ** 31
        player[19] = UNITS
        env.follow_ds(player)
        np.testing.assert_allclose(env.state(0)["position"], [1.23, 3.45, -0.45], atol=1e-5)
        with self.assertRaises(ValueError):
            env.follow_ds(player[:-1])
        plain = self.env(ds_body=False)
        with self.assertRaises(NativeError):
            plain.follow_ds(player)


if __name__ == "__main__":
    unittest.main()
