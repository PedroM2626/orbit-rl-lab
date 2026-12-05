"""The DS player's fire reaction, triggered by a native flame contact."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tests.test_ds_flame import BatchEnv, IDLE, ROOT, _find_library, arena


@unittest.skipUnless(_find_library(None).is_file(), "needs a built native library")
class DsBurnTest(unittest.TestCase):
    def test_burn_hop_running_damage_and_recovery_follow_the_game(self):
        report = json.loads((ROOT / "benchmarks/ds_burn_fire_20261204.json").read_text(encoding="utf-8"))
        self.assertTrue(report["second_run_identical"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "burn.json"
            for name, scene in report["scenes"].items():
                level = arena([0, 1, 0], [0, 0, 6.3])
                if "floor_class" in scene:
                    level["platforms"] = []
                    level["meshes"] = [{"id": "floor", "vertices": [[-50, 0, -50], [50, 0, -50],
                                         [50, 0, 50], [-50, 0, 50]], "triangles": [[0, 2, 1], [0, 3, 2]],
                                         "surfaces": ["PLANE", "PLANE"]}]
                    level["ds_floor_classes"] = {"PLANE": scene["floor_class"]}
                path.write_text(json.dumps(level), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    for _ in range(220):
                        env.step(IDLE)
                        initial = env.state()
                        if "ds_burn" in initial:
                            break
                    self.assertEqual(initial["ds_burn"]["timer"], 81)
                    self.assertEqual(initial["health"], scene["health_before"] >> 8)
                    last = np.asarray(initial["position"])
                    floor = last[1]
                    for control, expected in enumerate(scene["samples"], 1):
                        buttons = expected["buttons"]
                        yaw = expected["wanted"] * math.tau / 65536
                        stick = (math.sin(yaw), math.cos(yaw)) if "R" in buttons else (0, 0)
                        action = np.array([[*stick, "B" in buttons, 0, 0]], dtype=np.float32)
                        env.step(action)
                        state = env.state()
                        with self.subTest(scene=name, control=control):
                            self.assertEqual(state["health"], expected["health_raw"] >> 8)
                            if expected["state"] == "0x21071fc":
                                self.assertEqual(state["ds_burn"], {k: expected[k] for k in ("timer", "work", "step")})
                            else:
                                self.assertNotIn("ds_burn", state)
                            position = np.asarray(state["position"])
                            movement = position - last
                            movement[1] = position[1] - floor
                            game = np.asarray(expected["offset_fixed"]) / 409_600
                            np.testing.assert_allclose(movement, game, atol=0.0002, rtol=0)
                        last = position
