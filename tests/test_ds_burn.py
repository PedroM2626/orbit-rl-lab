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

    def test_low_ceiling_slope_burn_and_moving_floor_class_follow_the_game(self):
        report = json.loads(
            (ROOT / "benchmarks/ds_slope_burn_ceiling_moving_20261205.json").read_text(encoding="utf-8")
        )
        self.assertTrue(report["second_run_identical"])
        low = report["scenes"]["has_low_ceiling"]
        self.assertTrue(low["heights"]["149.9"]["stayed_crouched"])
        self.assertTrue(low["heights"]["150.0"]["stayed_crouched"])
        self.assertFalse(low["heights"]["150.1"]["stayed_crouched"])
        self.assertTrue(low["crawl_130"]["entered_crawl"])
        self.assertFalse(low["crawl_130"]["stood_up"])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            base = {
                "schema_version": 1, "id": "ds_check", "name": "DS check", "physics_profile": "mario64_ds",
                "spawn": {"position": [0.0, 0.55, 0.0], "yaw": 0.0},
                "bounds": {"min": [-50, -50, -50], "max": [50, 50, 50]},
                "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                "player_physics": {"ds_motion": True},
                "variants": [{"id": "main"}], "default_variant": "main",
                "platforms": [], "meshes": [],
            }
            crouch = np.array([[0, 0, 0, 1, 0]], dtype=np.float32)
            fwd = np.array([[0, 1, 0, 0, 0]], dtype=np.float32)
            for height, stays_low in ((1.49, True), (1.50, True), (1.51, False)):
                level = {
                    **base,
                    "meshes": [
                        {"id": "floor", "vertices": [[-10, 0, -10], [10, 0, -10], [10, 0, 10], [-10, 0, 10]],
                         "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["FLAT", "FLAT"]},
                        {"id": "ceil", "vertices": [[-10, height, -10], [10, height, -10], [10, height, 10], [-10, height, 10]],
                         "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": ["CEIL", "CEIL"]},
                    ],
                }
                path.write_text(json.dumps(level), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    for _ in range(15):
                        env.step(crouch)
                    for _ in range(25):
                        env.step(IDLE)
                    z0 = env.state()["position"][2]
                    for _ in range(10):
                        env.step(fwd)
                    dz = env.state()["position"][2] - z0
                if stays_low:
                    self.assertLess(dz, 0.05, f"expected low ceiling hold at H={height}")
                else:
                    self.assertGreater(dz, 0.30, f"expected stand-up at H={height}")

            # 19.38 deg TTC slope burn uphill & downhill against DeSmuME capture.
            ny = 3864 / 4096.0
            nz = math.sqrt(1.0 - ny * ny)
            slope_tan = nz / ny
            z0, z1 = -40.0, 40.0
            y0, y1 = -slope_tan * z0, -slope_tan * z1
            for label, yaw in (("uphill", math.pi), ("downhill", 0.0)):
                scene = report["scenes"]["slope_burn"][label]
                lvl = arena([0, 0.55, 0], [0, -slope_tan * 6.3 + 0.5, 6.3])
                lvl["spawn"] = {"position": [0.0, 0.55, 0.0], "yaw": yaw}
                lvl["player_physics"] = {"ds_motion": True}
                lvl["platforms"] = []
                lvl["meshes"] = [{
                    "id": "ramp",
                    "vertices": [[-20, y0, z0], [20, y0, z0], [20, y1, z1], [-20, y1, z1]],
                    "triangles": [[0, 2, 1], [0, 3, 2]],
                    "surfaces": ["RAMP", "RAMP"],
                }]
                lvl["ds_floor_classes"] = {"RAMP": 2}
                path.write_text(json.dumps(lvl), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    for _ in range(250):
                        env.step(IDLE)
                        st0 = env.state()
                        if "ds_burn" in st0:
                            break
                    p0 = np.asarray(st0["position"])
                    emu_land_y = scene["samples"][14]["offset_fixed"][1] / 409_600
                    for idx, exp in enumerate(scene["samples"], 1):
                        env.step(IDLE)
                        st = env.state()
                        with self.subTest(slope=label, control=idx):
                            self.assertEqual(st["health"], exp["health_raw"] >> 8)
                            self.assertEqual(st["ds_burn"], {k: exp[k] for k in ("timer", "work", "step")})
                            if idx >= 15:
                                dp = np.asarray(st["position"]) - p0
                                emu = np.asarray(exp["offset_fixed"]) / 409_600
                                self.assertAlmostEqual(float(dp[2]), float(emu[2]), delta=0.025)
                                self.assertAlmostEqual(float(dp[1]), float(emu[1] - emu_land_y), delta=0.015)

            # Moving rotating gear mesh with ds_floor_classes=1 (confirmed in DeSmuME) plants burn without hop.
            for row in report["scenes"]["moving_floor_classes"]["gear_slow"]:
                self.assertEqual(row["floor_class"], 1)
            gear_lvl = arena([0, 1.0, 6.3], [0, 0.55, 0])
            gear_lvl["player_physics"] = {"ds_motion": True}
            gear_lvl["platforms"] = []
            gear_lvl["meshes"] = [{
                "id": "gear",
                "vertices": [[-20, 0, -20], [20, 0, -20], [20, 0, 20], [-20, 0, 20]],
                "triangles": [[0, 2, 1], [0, 3, 2]],
                "surfaces": ["GEAR", "GEAR"],
                "position": [0.0, 0.0, 0.0],
                "rotation": [0.0, 0.0, 0.0],
                "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.5},
            }]
            gear_lvl["ds_floor_classes"] = {"GEAR": 1}
            path.write_text(json.dumps(gear_lvl), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                for _ in range(250):
                    env.step(IDLE)
                    st = env.state()
                    if "ds_burn" in st:
                        break
                self.assertIn("ds_burn", st)
                y0_gear = st["position"][1]
                for _ in range(15):
                    env.step(IDLE)
                    self.assertAlmostEqual(env.state()["position"][1], y0_gear, delta=0.02)
                self.assertEqual(env.state()["ds_burn"]["step"], 1)
