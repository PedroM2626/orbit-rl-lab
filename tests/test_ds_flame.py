"""Aimed DS fire through the native simulator and the emulator recordings."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library

IDLE = np.zeros((1, 5), dtype=np.float32)


def arena(actor, feet):
    x, y, z = feet
    return {
        "schema_version": 1, "id": "ds_fire_fixture", "name": "DS fire fixture",
        "physics_profile": "mario64_ds", "player_physics": {"ds_motion": True},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "bounds": {"min": [-60, -60, -60], "max": [60, 60, 60]}, "max_steps": 1000,
        "platforms": [{"id": "floor", "shape": "box", "position": [0, actor[1] - 1.5, 0], "size": [100, 1, 100]}],
        "enemies": [{"id": "flame", "kind": "ds_flame", "position": actor, "radius": 0.5,
                     "ds_flame": {"yaw": 0, "unit_scale": 0.01}}],
        "spawn": {"position": [x, y + 0.45, z], "yaw": 0},
    }


@unittest.skipUnless(_find_library(None).is_file(), "needs a built native library")
class DsFlameTest(unittest.TestCase):
    def test_firing_and_early_projectile_path_match_both_game_recordings(self):
        report = json.loads((ROOT / "benchmarks/ds_flame_chomp_20261204.json").read_text(encoding="utf-8"))
        self.assertTrue(report["second_run_identical"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "flame.json"
            for name, min_timer in (("front", 61), ("diagonal", 92)):
                scene = report["scenes"][name]
                home, start = ([part / 409_600 for part in scene[field]] for field in ("home_fixed", "player_start_fixed"))
                path.write_text(json.dumps(arena(home, start)), encoding="utf-8")
                samples = scene["samples"]
                first = next(index for index, row in enumerate(samples) if row["following"])
                checked = 0
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    for actual in samples[first:first + 187]:
                        env.step(IDLE)
                        state = env.state()
                        emitter = state["ds_flames"]["flame"]
                        self.assertEqual(emitter, {field: actual[field] for field in emitter})
                        expected = actual["fire"]
                        if expected is None or expected["timer"] < min_timer:
                            continue
                        fire, = state["ds_fires"]
                        self.assertEqual(fire["timer"], expected["timer"])
                        self.assertEqual(fire["yaw"], expected["yaw"])
                        self.assertEqual(fire["rise_fixed"], expected["rise_fixed"])
                        position = np.asarray(expected["position_fixed"]) / 409_600
                        np.testing.assert_allclose(fire["position"], position, atol=0.0001, rtol=0)
                        checked += 1
                self.assertEqual(checked, 41 if name == "front" else 13)

    def test_fire_expires_or_disappears_on_a_wall(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "flame.json"
            for wall in (False, True):
                document = arena([0, 1, 0], [0, 2.5, 6.3])
                document["platforms"].append({"id": "high", "shape": "box",
                                              "position": [0, 2.4, 6.3], "size": [3, 0.2, 3]})
                if wall:
                    document["platforms"].append({"id": "wall", "shape": "box",
                                                  "position": [0, 0.75, 3], "size": [5, 1.5, 0.1]})
                path.write_text(json.dumps(document), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    fire_frames = 0
                    initial_yaw = None
                    turned = False
                    for _ in range(260):
                        env.step(IDLE)
                        fires = env.state()["ds_fires"]
                        if fires:
                            fire_frames += 1
                            if initial_yaw is None:
                                initial_yaw = fires[0]["yaw"]
                            turned |= fires[0]["yaw"] != initial_yaw
                        elif fire_frames:
                            break
                    if wall:
                        self.assertTrue(0 < fire_frames < 25)
                    else:
                        self.assertEqual(fire_frames, 105)
                        self.assertTrue(turned)
                    self.assertEqual(env.state()["health"], 8)

    def test_fire_harms_the_player_and_is_consumed(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "flame.json"
            for ds_motion in (True, False):
                document = arena([0, 1, 0], [0, 0, 6.3])
                document["player_physics"]["ds_motion"] = ds_motion
                path.write_text(json.dumps(document), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    for _ in range(230):
                        env.step(IDLE)
                        state = env.state()
                        if "ds_burn" in state:
                            break
                    self.assertEqual(state["ds_burn"]["timer"], 81)
                    self.assertEqual(state["health"], 8)
                    self.assertEqual(state["ds_fires"], [])
                    env.step(IDLE)
                    self.assertEqual(env.state()["health"], 7)
