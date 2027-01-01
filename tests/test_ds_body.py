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


def level(extra=None, **physics):
    side = 60.0
    return {**(extra or {}), "schema_version": 1, "id": "ds_body_lab", "name": "DS body lab", "game": "Super Mario 64 DS",
            "physics_profile": "mario64_ds", "spawn": {"position": [0, 0.5, 0], "yaw": 0},
            "bounds": {"min": [-side, -20, -side], "max": [side, 90, side]}, "max_steps": 5000,
            "player_physics": {"ds_motion": True, "ds_body": True, "ds_pad": True, **physics},
            "meshes": [{"id": "floor", "vertices": [[-side, 0, -side], [side, 0, -side], [side, 0, side], [-side, 0, side]],
                        "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["FLOOR", "FLOOR"], "ds_depth": 0.6}]}


@unittest.skipUnless(READY, "needs a built native library that follows the DS game")
class Lab(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def env(self, character="mario", extra=None, **physics):
        path = self.folder / "lab.json"
        path.write_text(json.dumps(level(extra, **physics)), encoding="utf8")
        env = BatchEnv(path, seed=0, character=character)
        self.addCleanup(env.close)
        env.reset(seed=0)
        for _ in range(20):
            self.press(env)
        return env

    @staticmethod
    def press(env, stick=(0.0, 0.0), jump=False, crouch=False, attack=False):
        env.step(np.array([[*stick, float(jump), float(crouch), float(attack)]], np.float32))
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


class GameBody(Lab):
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


def water(height):
    side = 60.0
    corners = ((-side, -side), (side, -side), (side, side), (-side, side))
    return {"water": [{"id": "water", "depth": 100.0, "vertices": [[x, height, z] for x, z in corners],
                       "triangles": [[0, 2, 1], [0, 3, 2]]}]}


class GameAttacks(Lab):
    """`player_physics.ds_attack`: the punches, the dive and the tongue."""

    def run_up(self, **options):
        env = self.env(ds_attack=True, **options)
        for _ in range(40):
            state = self.press(env, NORTH)
        return env, state

    def test_a_standing_punch_keeps_his_place(self):
        env = self.env(ds_attack=True)
        before = np.array(env.state(0)["position"])
        for count in range(20):
            state = self.press(env, attack=count == 0)
        np.testing.assert_allclose(state["position"], before, atol=0.02)

    def test_attacking_at_full_speed_dives(self):
        env, before = self.run_up()
        state = self.press(env, NORTH, attack=True)
        self.assertFalse(state["grounded"])
        self.assertGreater(np.linalg.norm(state["velocity"]), np.linalg.norm(before["velocity"]))

    def test_without_the_option_the_button_does_nothing_new(self):
        runs = []
        for attack in (False, True):
            env = self.env()
            for count in range(60):
                state = self.press(env, NORTH, attack=attack and count == 40)
            runs.append(state["position"])
        np.testing.assert_array_equal(*runs)


class GameWater(Lab):
    """Swimming, metal Mario under water, the wings, the balloon and the handstand."""
    CAPS = {"metal": 8, "wings": 16, "balloon": 32}

    def put(self, env, height, action=FALL, cap=None, **fields):
        player = [0] * 33
        player[1], player[7], player[8], player[9] = height * UNITS, -4 * UNITS, -75 * UNITS, action
        player[17], player[19], player[21], player[30] = 2, UNITS, 0, height * UNITS
        player[16] = fields.pop("contact", 0)
        player[25] = self.CAPS.get(cap, 0)
        for name, value in fields.items():
            player[{"stage": 11, "combo": 12}[name]] = value
        env.follow_ds(player)

    def feet(self, state):
        return state["position"][1] * 100 - 45

    def test_he_floats_under_the_surface_and_jumps_out(self):
        env = self.env(extra=water(8.0))
        self.put(env, 500)
        for _ in range(180):
            state = self.press(env)
        self.assertAlmostEqual(self.feet(state), 720, delta=0.5)
        state = self.press(env, (0.0, -1.0), jump=True)
        self.assertAlmostEqual(state["velocity"][1] / 0.3, 38, delta=0.5)

    def test_strokes_carry_him_and_he_glides_on(self):
        env = self.env(extra=water(30.0))
        self.put(env, 1500)
        for _ in range(60):
            self.press(env)
        for _ in range(16):
            state = self.press(env, jump=True)
        fast = np.linalg.norm(np.array(state["velocity"])[[0, 2]]) / 0.3
        for _ in range(8):
            state = self.press(env)
        slow = np.linalg.norm(np.array(state["velocity"])[[0, 2]]) / 0.3
        self.assertAlmostEqual(fast, 10, delta=1.5)
        self.assertTrue(0 < slow < fast)

    def test_deep_water_costs_health_and_the_surface_gives_it_back(self):
        env = self.env(extra=water(60.0))
        full = env.state(0)["health"]
        self.put(env, 300)
        for _ in range(300):
            state = self.press(env)
        self.assertEqual(state["health"], full - 1)
        self.put(env, 5900)
        for _ in range(120):
            state = self.press(env)
        self.assertEqual(state["health"], full)

    def test_metal_mario_walks_on_the_bottom(self):
        env = self.env(extra=water(30.0))
        self.put(env, 100, cap="metal")
        for _ in range(90):
            state = self.press(env, NORTH)
        self.assertAlmostEqual(self.feet(state), 0, delta=0.5)
        self.assertAlmostEqual(np.linalg.norm(state["velocity"]) / 0.3, 20, delta=0.5)
        state = self.press(env, NORTH, jump=True)
        self.assertAlmostEqual(state["velocity"][1] / 0.3, 28, delta=2)

    def test_the_third_jump_with_the_wings_flies(self):
        peaks = []
        for cap in (None, "wings"):
            env = self.env()
            self.put(env, 0, WAIT, cap, contact=1, stage=1, combo=8)
            state = self.press(env, jump=True)
            peaks.append(state["velocity"][1] / 0.3)
        self.assertGreater(peaks[1], 85)
        self.assertLess(peaks[0], 60)
        for _ in range(60):
            state = self.press(env, jump=True)
        self.assertFalse(state["grounded"])

    def test_the_balloon_floats_up_with_each_press(self):
        env = self.env()
        self.put(env, 1000, cap="balloon")
        for _ in range(30):
            state = self.press(env)
        self.assertAlmostEqual(state["velocity"][1] / 0.3, -6, delta=0.5)
        self.assertGreater(self.press(env, jump=True)["velocity"][1], 0)

    def test_a_handstand_on_top_of_the_pole(self):
        pole = {"poles": [{"id": "pole", "position": [0, 0, 0], "height": 5.0, "radius": 0.53, "handstand": True}]}
        rises = []
        for lets_go in (True, False):
            env = self.env(extra=pole)
            self.put(env, 300)
            for _ in range(60):
                self.press(env, NORTH)
            if lets_go:
                self.press(env)
            for _ in range(30):
                self.press(env, NORTH)
            rises.append(self.press(env, jump=True)["velocity"][1] / 0.3)
        self.assertAlmostEqual(rises[0], 58, delta=5)


if __name__ == "__main__":
    unittest.main()
