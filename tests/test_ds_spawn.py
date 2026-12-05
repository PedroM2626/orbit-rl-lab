"""The reusable DS tag and its lit Bob-omb through the native runtime."""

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


def layout(report, horizontal_offset=0.0):
    tag, spawn = ([part / 409_600 for part in report[field]] for field in ("tag_fixed", "spawn_fixed"))
    return {
        "schema_version": 1, "id": "ds_spawn_fixture", "name": "DS spawner fixture",
        "physics_profile": "mario64_ds", "player_physics": {"ds_motion": True},
        "spawn": {"position": [tag[0] + horizontal_offset, tag[1] + 0.45, tag[2]], "yaw": 0},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "bounds": {"min": [-70, -70, -70], "max": [70, 70, 70]}, "max_steps": 1000,
        "platforms": [{"id": "floor", "shape": "box", "position": [0, tag[1] - 0.5, 0], "size": [100, 1, 100]}],
        "ds_enemy_spawners": [{"id": "tag", "position": spawn, "yaw": 0, "unit_scale": 0.01,
                               "tag_position": tag, "tag_radius": 3, "tag_height": 4, "hold_controls": 150}],
    }


@unittest.skipUnless(_find_library(None).is_file(), "needs a built native library")
class DsSpawnerTest(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT / "benchmarks/ds_enemy_spawner_20261204.json").read_text(encoding="utf-8"))
        self.assertTrue(self.report["second_run_identical"])

    def test_tag_timing_and_early_chase_match_the_game(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "spawner.json"
            path.write_text(json.dumps(layout(self.report)), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                for control, expected in enumerate(self.report["samples"][:152]):
                    env.step(IDLE)
                    tag = env.state()["ds_enemy_spawners"]["tag"]
                    with self.subTest(control=control):
                        self.assertEqual(tag["hold"], expected["hold"])
                        source = expected["bomb"]
                        self.assertEqual(bool(tag["bombs"]), source is not None)
                        if source is None or control > 30:
                            continue
                        bomb, = tag["bombs"]
                        self.assertEqual(bomb["fuse"], source["fuse"])
                        self.assertEqual(bomb["speed"] * 4096, source["speed_fixed"])
                        self.assertEqual(bomb["rise_fixed"], source["rise_fixed"])
                        position = np.asarray(source["position_fixed"]) / 409_600
                        np.testing.assert_allclose(bomb["position"], position, atol=0.0003, rtol=0)
                self.assertEqual(tag["detonated"], 1)
                self.assertEqual(tag["spawned"], 1)
                env.step(IDLE)
                self.assertEqual(env.state()["ds_enemy_spawners"]["tag"]["spawned"], 2)

    def test_standing_outside_the_tag_does_not_spawn_a_bomb(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "spawner.json"
            path.write_text(json.dumps(layout(self.report, horizontal_offset=4.4)), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                for _ in range(160):
                    env.step(IDLE)
                tag = env.state()["ds_enemy_spawners"]["tag"]
                self.assertEqual(tag["hold"], 0)
                self.assertEqual(tag["spawned"], 0)
