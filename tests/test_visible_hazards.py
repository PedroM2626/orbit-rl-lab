import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from build_actor_lab import build_lab
from mario_rl import BatchEnv
from mario_rl.env import _bind, _find_library

PLACE = [0.0, 0.0, 6.0]
JET = {"range": 4.0, "radius": 0.3, "trigger_distance": 40.0, "grow_seconds": 0.03, "full_seconds": 1.47,
       "shrink_seconds": 0.03, "rest_seconds": 3.5, "angular_speed": 0.0, "direction": [0.0, 1.0, 0.0]}


@unittest.skipUnless(hasattr(_bind(_find_library(None)), "mrl_set_flame_jet"), "needs a library with mrl_set_flame_jet")
class VisibleHazardTests(unittest.TestCase):
    def play(self, hazard, observe=True):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        level = build_lab()
        spawn = level["spawn"]["position"]
        level.update(enemies=[], observe_hazards=observe, hazards=[
            {"id": "danger", "position": [a + b for a, b in zip(spawn, PLACE)], "size": [1, 1, 1], **hazard}])
        path = Path(folder.name) / "level.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        env = BatchEnv(path, num_envs=1, seed=0)
        self.addCleanup(env.close)
        env.reset(seed=0)
        return env

    def seen(self, env):
        env.step(np.zeros((1, 5), np.float32))
        return env.observations[0, 24:30].copy(), env.state(0)["position"]

    def test_a_fire_bar_is_seen_where_it_burns_and_how_it_moves(self):
        env = self.play({"kind": "fire_bar", "fire_bar": {"balls": 4, "sticks": 1, "angular_speed": 1.0}})
        env.set_fire_bar("danger", (0, 0, -1))  # toward him
        toward, _ = self.seen(env)
        env.set_fire_bar("danger", (0, 0, 1))
        away, _ = self.seen(env)
        self.assertLess(np.linalg.norm(toward[:3]), np.linalg.norm(away[:3]))
        # A turn of 1 rad/s moves the tip sideways, by its distance from the middle each second.
        self.assertGreater(abs(toward[3]), 5 * abs(toward[5]))
        self.assertAlmostEqual(np.linalg.norm(toward[3:]) * 10, 4.4, delta=0.3)

    def test_floors_that_hurt_and_missing_floors_are_seen(self):
        for observe, surface, expected in ((True, "SURFACE_DEFAULT", 0), (True, "SURFACE_BURNING", 1), (True, "SURFACE_NEEDLE", 1),
                                           (True, None, -1), (False, "SURFACE_BURNING", 0)):
            level = build_lab()
            spawn = level["spawn"]["position"]
            corners = [[-4, 0, -4], [-4, 0, 4], [4, 0, 4], [4, 0, -4]]
            level.update(enemies=[], hazards=[], platforms=[], observe_hazards=True, observe_dangers=observe, meshes=[])
            if surface:
                level["meshes"] = [{"id": "floor", "position": [spawn[0], spawn[1] - 3, spawn[2]], "vertices": corners,
                                    "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": [surface] * 2}]
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "level.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                env = BatchEnv(path, num_envs=1, seed=0)
                env.reset(seed=0)
                self.assertEqual(env.observations[0, [14, 15, 16, 42, 43]].tolist(), [expected] * 5, surface)
                env.close()

    def test_a_turning_platform_tells_when_its_floor_comes_and_goes(self):
        """Three arcs of 60 degrees turn below him, 1 rad/s: a floor for 1.05 seconds, then none for as long."""
        def rim(degrees, radius):
            return [radius * math.sin(math.radians(degrees)), 0, radius * math.cos(math.radians(degrees))]

        for speed in (1.0, -1.0):
            level = build_lab()
            x, y, z = level["spawn"]["position"]
            corners = [rim(a, r) for turn in (0, 120, 240) for a in (turn, turn + 60) for r in (3, 9)]
            arcs = [[k + i for i in t] for k in (0, 4, 8) for t in ((0, 1, 2), (2, 1, 3))]
            level.update(enemies=[], hazards=[], observe_turning=True, meshes=[{
                "id": "ring", "position": [x - 6, y - 8, z], "vertices": corners, "triangles": arcs,
                "surfaces": ["SURFACE_DEFAULT"] * 6, "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": speed}}])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "level.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                env = BatchEnv(path, num_envs=1, seed=0)
                env.reset(seed=0)
                told, there = [], []
                for _ in range(130):
                    env.step(np.zeros((1, 5), np.float32))
                    place = env.state(0)["position"]
                    self.assertAlmostEqual(env.observations[0, 57] * 20, place[1] - (y - 8), delta=0.01)
                    told.append(float(env.observations[0, 48]) * 5)
                    # A ray from below the lab's floor down to the ring.
                    ray = [place[0], y - 7, place[2], 0, -1, 0]
                    there.append(float(env.raycast(np.array([[ray]], np.float32), 2.0)[0, 0]) < 2)
                env.close()
            told, there = np.array(told), np.array(there)
            self.assertGreater(np.mean((told > 0) == there), 0.95)
            self.assertAlmostEqual(np.abs(told).max(), math.pi / 3, delta=0.05)
            changes = np.flatnonzero(there[1:] != there[:-1]) + 1
            self.assertGreaterEqual(len(changes), 3)
            for now, change in ((c - 15, c) for c in changes if c > 15):
                self.assertAlmostEqual(abs(told[now]), (change - now) / 30, delta=0.07)

    def test_the_third_turning_platform_takes_the_place_of_the_clock(self):
        """Quarter discs at 6, 9, 15 and 30 m below him, listed out of order."""
        level = build_lab()
        x, y, z = level["spawn"]["position"]
        corners = [[-9, 0, -9], [9, 0, -9], [9, 0, 0], [-9, 0, 0]]
        rings = [{"id": f"ring{away}", "position": [x, y - away, z + 3], "vertices": corners,
                  "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["SURFACE_DEFAULT"] * 2,
                  "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": speed}}
                 for away, speed in ((15, 0.5), (6, 1.0), (30, 0.25), (9, -1.0))]
        level.update(enemies=[], hazards=[], observe_turning=True, meshes=rings)
        seen = []
        for third in (False, True):
            level["observe_third_turning"] = third
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "level.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                env = BatchEnv(path, num_envs=1, seed=0)
                env.reset(seed=0)
                here = env.state(0)["position"][1]
                seen.append(env.observations[0].copy())
                env.close()
        two, three = seen
        np.testing.assert_allclose(three[[57, 61, 22]] * 20, np.array([6, 9, 15]) + here - y, atol=0.02)
        self.assertLessEqual(abs(three[23] * 5), 2 * math.pi)
        self.assertNotEqual(three[23], 0)
        rest = np.delete(np.arange(64), [22, 23])
        np.testing.assert_array_equal(two[rest], three[rest])
        self.assertAlmostEqual(two[22] ** 2 + two[23] ** 2, 1, delta=1e-5)  # sine and cosine of the clock

    def test_a_jet_tells_whether_it_burns_and_for_how_long(self):
        env = self.play({"kind": "flame_jet", "flame_jet": JET})
        env.set_flame_jet("danger", 0.5)
        burning, _ = self.seen(env)
        env.set_flame_jet("danger", 2.0)
        resting, _ = self.seen(env)
        self.assertEqual((burning[3], resting[3]), (1, -1))
        self.assertAlmostEqual(burning[4] * 3, 1.0, delta=0.05)
        self.assertAlmostEqual(resting[4] * 3, 3.0, delta=0.05)
        self.assertAlmostEqual(math.hypot(burning[0], burning[2]) * 10, 6, delta=0.1)

    def test_a_bullet_bill_stands_where_the_running_game_has_it(self):
        env = self.play({"kind": "flame_jet", "flame_jet": JET})
        if not hasattr(env._lib, "mrl_set_galaxy_actor"):
            self.skipTest("needs a library with mrl_set_galaxy_actor")
        level = json.loads(Path(env.level).read_text(encoding="utf-8"))
        place = np.add(level["spawn"]["position"], [0, 1, 9]).tolist()
        level.update(hazards=[], observe_dangers=True, enemies=[{
            "id": "bill", "kind": "bobomb", "position": np.add(place, [0, 0, 60]).tolist(),
            "galaxy_actor": {"kind": "killer", "front": [0, 0, -1], "up": [0, 1, 0], "start_distance": 20.0,
                             "turn": 0.9997, "appears": "Zone:1"}}])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            env = BatchEnv(path, num_envs=1, seed=0)
            env.reset(seed=0)
            here = np.array(env.state(0)["position"])
            for there in (False, True, False):
                env.set_galaxy_actor("bill", place, (0, 0, -12), there)
                env.follow(here, np.zeros(3), True, np.array([0, 1, 0]))
                seen = env.observations[0, 24:30]
                away = np.linalg.norm(np.array(place) - here) if there else 0
                self.assertAlmostEqual(np.linalg.norm(seen[:3]) * 10, away, delta=0.01)
                self.assertAlmostEqual(np.linalg.norm(seen[3:]) * 10, 7.2 if there else 0, delta=0.01)
            with self.assertRaises(Exception):
                env.set_galaxy_actor("nobody", place, (0, 0, 0))
            env.close()

    def test_other_levels_keep_their_observation(self):
        seen = [self.seen(self.play({"kind": "flame_jet", "flame_jet": dict(JET, range=size)}, observe=False))[0]
                for size in (1.0, 4.0)]
        np.testing.assert_array_equal(*seen)

    def test_the_live_jets_put_the_copy_at_the_same_moment(self):
        import dolphin_policies

        place = [1.0, 2.0, 3.0]
        level = {"hazards": [{"id": "steam", "kind": "flame_jet", "position": place, "flame_jet": JET,
                              "source": {"class": "LavaSteam"}}]}
        put = []

        class Mirror:
            def set_flame_jet(self, name, seconds):
                put.append((name, round(seconds, 2)))

        turning = dolphin_policies.Turning(level)
        for state, frames in (("burn", 30), ("end", 30), ("wait", 60), ("switch", 500)):
            turning.show({"jets": [[100.0, 200.0, 300.0, state, frames]]}, Mirror())
        self.assertEqual(put, [("steam", 0.5), ("steam", 2.0), ("steam", 4.0), ("steam", 3.0)])


if __name__ == "__main__":
    unittest.main()
