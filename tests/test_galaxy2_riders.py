"""Cloud Mario and Mario on Yoshi against numbers read from Super Mario Galaxy 2 in Dolphin."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv  # noqa: E402

# The movement of the game, from the local calibrated course; levels imported from a disc are not in the repository.
COURSE = ROOT / "levels/supreme_challenge_calibrated_original.json"
if not COURSE.is_file():
    raise unittest.SkipTest("needs the local import levels/supreme_challenge_calibrated_original.json")
PHYSICS = json.loads(COURSE.read_text(encoding="utf-8"))["player_physics"]
# What Galaxy 2 does otherwise than Galaxy 1, whose course this is.
PHYSICS["ground_response"]["galaxy_walk"].update(inertia_release=0.5, turn={"inertia_slip": 0.86})
PHYSICS["galaxy_foot"]["stance"] = {"level": True}
PHYSICS["galaxy_moves"].update(pound_fall_frame=18, pound_spin_fall_frame=43)
for law in ("galaxy_gravity", "galaxy_shock", "galaxy_blow"):
    del PHYSICS[law]


class Arena:
    def __init__(self, item, **options):
        level = {
            "schema_version": 1, "id": "rider", "name": "Rider", "physics_profile": "galaxy",
            "spawn": {"position": [0, 0.55, 0], "yaw": math.pi},
            "gravity": {"mode": "uniform", "vector": [0, -28, 0], "retain_direction": True},
            "bounds": {"min": [-200, -90, -200], "max": [200, 90, 200]}, "max_steps": 10000,
            "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [150, 1, 150]}],
            "collectibles": [{"id": "item", "position": [0, 0.55, 0], "kind": item, "radius": 0.75, "value": 1}],
            "player_physics": PHYSICS, **options,
        }
        self.folder = tempfile.TemporaryDirectory()
        path = Path(self.folder.name) / "level.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        self.env = BatchEnv(path, seed=0)
        self.env.reset(seed=0)
        self.go(spin=1)
        self.go(90)
        self.start = np.array(self.state["position"])

    @property
    def state(self):
        return self.env.state(0)

    def go(self, controls=1, x=0, y=0, jump=0, crouch=0, spin=0):
        for _ in range(controls):
            self.env.step(np.array([[x, y, jump, crouch, spin]], np.float32))

    def moved(self):
        return np.array(self.state["position"]) - self.start

    def close(self):
        self.env.close()
        self.folder.cleanup()


class Yoshi(unittest.TestCase):
    def setUp(self):
        self.arena = Arena("yoshi_egg", yoshi={"source_laws": True})
        self.addCleanup(self.arena.close)
        self.assertTrue(self.arena.state["riding_yoshi"])

    def test_the_run_gains_speed_as_in_the_game(self):
        self.arena.go(10, y=1)
        self.assertAlmostEqual(self.arena.moved()[2], 0.326, delta=0.01)
        self.arena.go(20, y=1)
        self.assertAlmostEqual(self.arena.moved()[2], 4.608, delta=0.02)
        self.arena.go(20)
        self.assertAlmostEqual(self.arena.moved()[2], 6.173, delta=0.03)

    def test_a_tapped_jump_and_a_held_one_with_its_flutter(self):
        self.arena.go(jump=1)
        self.arena.go(6)
        self.assertAlmostEqual(self.arena.moved()[1], 1.663, delta=0.01)
        self.arena.go(40)
        self.arena.go(13, jump=1)
        self.assertAlmostEqual(self.arena.moved()[1], 2.782, delta=0.03)
        self.arena.go(12, jump=1)
        self.assertAlmostEqual(self.arena.moved()[1], 2.104, delta=0.02)
        self.arena.go(25, jump=1)
        self.assertAlmostEqual(self.arena.moved()[1], 5.932, delta=0.02)

    def test_a_spin_in_the_air_lifts_him_once(self):
        self.arena.go(8, jump=1)
        self.arena.go(spin=1)
        self.arena.go(10)
        self.assertAlmostEqual(self.arena.moved()[1], 3.278, delta=0.01)
        self.arena.go(spin=1)
        self.arena.go(2)
        self.assertLess(self.arena.moved()[1], 3.21)

    def test_a_spin_on_the_floor_holds_the_run_back(self):
        self.arena.go(12, y=1)
        self.arena.go(y=1, spin=1)
        self.arena.go(13, y=1)
        self.assertAlmostEqual(self.arena.moved()[2], 2.777, delta=0.02)

    def test_he_hops_backwards_off_the_saddle(self):
        self.arena.go(10, crouch=1)
        self.arena.go(crouch=1, jump=1)
        self.assertFalse(self.arena.state["riding_yoshi"])
        self.arena.go(14)
        rise = self.arena.moved()
        self.assertAlmostEqual(rise[1], 4.398, delta=0.03)
        # He looks along -z.
        self.assertAlmostEqual(rise[2], 0.93, delta=0.1)


class Cloud(unittest.TestCase):
    def setUp(self):
        self.arena = Arena("cloud_flower", cloud={
            "source_laws": True,
            "stationary_jump": {"launch_speed": 14.4, "gravity_scale": 1.157142857142857, "release_multiplier": 2.0}})
        self.addCleanup(self.arena.close)
        self.assertTrue(self.arena.state["cloud_form"])

    def test_a_held_jump_rises_and_falls_as_in_the_game(self):
        self.arena.go(14, jump=1)
        self.assertAlmostEqual(self.arena.moved()[1], 3.314, delta=0.02)
        self.arena.go(9, jump=1)
        self.arena.go(9)
        self.assertAlmostEqual(self.arena.moved()[1], 0.371, delta=0.02)

    def test_the_cloud_of_a_spin_on_the_floor_lifts_him(self):
        self.arena.go(spin=1)
        for controls, height in ((6, 0.41), (4, 1.44), (6, 1.75), (20, 1.62)):
            self.arena.go(controls)
            self.assertAlmostEqual(self.arena.moved()[1], height, delta=0.04)


if __name__ == "__main__":
    unittest.main()
