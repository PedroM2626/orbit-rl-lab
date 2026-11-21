"""Reference-route validation never substitutes waypoints for native success."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from plan_guided_course import navigate, route_points
from verify_sequences import saved_controls

try:
    READY = _find_library(None).is_file()
except FileNotFoundError:
    READY = False


class RouteData(unittest.TestCase):
    def test_scale_and_malformed_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "route.json"
            path.write_text(json.dumps({"waypoints": [[0, 0, 0], [100, 0, 0]]}))
            np.testing.assert_equal(route_points(path, 0.01), [[0, 0, 0], [1, 0, 0]])
            for scale in (0, -1, float("nan")):
                with self.assertRaises(ValueError):
                    route_points(path, scale)
            for points in (
                [[0, 0, 0]],
                [[0, 0], [1, 1]],
                [[0, 0, 0], [float("inf"), 0, 0]],
            ):
                path.write_text(json.dumps({"waypoints": points}))
                with self.assertRaises(ValueError):
                    route_points(path, 1)


@unittest.skipUnless(READY, "needs the native library")
class NativeRoute(unittest.TestCase):
    def test_launcher_accepts_native_body_overlap_outside_its_center_radius(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            level, route, output = self.fixture(Path(folder))
            document = json.loads(level.read_text())
            document["launchers"] = [
                {
                    "id": "launch",
                    "position": [0, 3.65, 0],
                    "radius": 3,
                    "path": [[0, 3.65, 0], [4, 0.5, 0]],
                    "flight_seconds": 0.1,
                    "charge_seconds": 0,
                }
            ]
            level.write_text(json.dumps(document))
            result = navigate(level, "main", route, output, max_hops=2, horizon=30)
            self.assertTrue(result["success"])
            recording = json.loads(output.read_text())
            with BatchEnv(level, variant="main") as env:
                for action in saved_controls(recording):
                    env.step(action[None, :])
                self.assertTrue(env.state()["success"])

    def test_trimmed_prefix_replays_original_controls_and_preserves_the_input(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            navigate(level, "main", route, output, max_hops=2, horizon=90)
            before = output.read_bytes()
            resumed = root / "resumed.json"
            result = navigate(
                level,
                "main",
                route,
                resumed,
                prefix=output,
                trim_prefix_steps=10,
                max_hops=2,
                horizon=90,
            )
            self.assertTrue(result["success"])
            self.assertEqual(output.read_bytes(), before)
            recording = json.loads(resumed.read_text())
            self.assertEqual(recording["prefix"]["trimmed_steps"], 10)
            with BatchEnv(level, variant="main") as env:
                for action in saved_controls(recording):
                    env.step(action[None, :])
                self.assertTrue(env.state()["success"])
            with self.assertRaisesRegex(ValueError, "separate output"):
                navigate(level, "main", route, output, prefix=output)
            self.assertEqual(output.read_bytes(), before)

    def test_surface_detour_uses_a_real_landing_beside_an_airborne_waypoint(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            level, route, output = self.fixture(Path(folder))
            document = json.loads(level.read_text())
            document["physics_profile"] = "galaxy"
            document["platforms"].append(
                {"id": "raised", "position": [6, 5, 0], "size": [10, 1, 6]}
            )
            document["collectibles"][0]["position"] = [7, 5.95, 0]
            level.write_text(json.dumps(document))
            route.write_text(
                json.dumps({"waypoints": [[0, 0, 0], [3, 7.5, 0], [7, 5.5, 0]]})
            )
            result = navigate(
                level,
                "main",
                route,
                output,
                max_hops=5,
                horizon=120,
                modes=["walk", "spin_backflip"],
                allow_air=True,
                surface_detours=True,
                lookahead=1,
            )
            self.assertTrue(result["success"])
            record = json.loads(output.read_text())
            self.assertTrue(
                any(row.get("surface_detour") for row in record["search_log"])
            )
            with BatchEnv(level, variant="main") as env:
                for action in saved_controls(record):
                    env.step(action[None, :])
                self.assertTrue(env.state()["success"])

    def test_automatic_beam_transport_is_replayed_from_spawn(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            level, route, output = self.fixture(Path(folder))
            document = json.loads(level.read_text())
            document["physics_profile"] = "galaxy"
            document["collectibles"][0]["position"] = [0, 9, 0]
            document["gravity_roads"] = [
                {
                    "id": "beam",
                    "position": [0, 10, 0],
                    "axis": [0, 1, 0],
                    "length": 20,
                    "radius": 2.5,
                    "unit_scale": 0.01,
                }
            ]
            level.write_text(json.dumps(document))
            route.write_text(json.dumps({"waypoints": [[0, 0, 0], [0, 9, 0]]}))
            result = navigate(level, "main", route, output, max_hops=3, horizon=90)
            self.assertTrue(result["success"])
            record = json.loads(output.read_text())
            self.assertTrue(any("gravity_road" in row for row in record["search_log"]))
            with BatchEnv(level, variant="main", num_envs=8) as env:
                for action in saved_controls(record):
                    env.step(np.repeat(action[None, :], 8, axis=0))
                self.assertTrue(all(env.state(i)["success"] for i in range(8)))

    def fixture(self, root, destination=4):
        level, route, output = (
            root / name for name in ("level.json", "route.json", "controls.json")
        )
        level.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "guided",
                    "name": "Guided validation",
                    "spawn": {"position": [0, 0.45, 0]},
                    "bounds": {"min": [-20] * 3, "max": [20] * 3},
                    "platforms": [
                        {"id": "floor", "position": [0, -0.5, 0], "size": [16, 1, 8]}
                    ],
                    "collectibles": [
                        {
                            "id": "goal",
                            "kind": "star",
                            "position": [4, 0.5, 0],
                            "radius": 0.4,
                        }
                    ],
                    "variants": [{"id": "main", "goal_star": "goal"}],
                }
            )
        )
        route.write_text(json.dumps({"waypoints": [[0, 0, 0], [destination, 0, 0]]}))
        return level, route, output

    def test_full_spawn_controls_replay_and_fingerprints_reject_stale_prefix(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            state = navigate(level, "main", route, output, max_hops=2, horizon=90)
            self.assertTrue(state["success"])
            record = json.loads(output.read_text())
            self.assertTrue(record["validated_native_success"])
            self.assertEqual(record["route_cursor"], 2)
            self.assertEqual(len(record["native_sha256"]), 64)
            for seed in (1, 19):
                with BatchEnv(level, variant="main", seed=seed) as env:
                    for action in saved_controls(record):
                        env.step(action[None, :])
                    self.assertTrue(env.state()["success"])
            route.write_text(json.dumps({"waypoints": [[0, 0, 0], [3, 0, 0]]}))
            with self.assertRaisesRegex(ValueError, "route_sha256 mismatch"):
                navigate(level, "main", route, root / "rejected.json", prefix=output)
            self.assertTrue(json.loads(output.read_text())["validated_native_success"])

    def test_route_endpoint_and_air_permission_cannot_award_success(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            level, route, output = self.fixture(Path(folder), destination=1)
            document = json.loads(level.read_text())
            document["collectibles"][0]["position"] = [4, 15, 0]
            level.write_text(json.dumps(document))
            with self.assertRaisesRegex(RuntimeError, "route ended without native"):
                navigate(
                    level, "main", route, output, max_hops=2, horizon=60, allow_air=True
                )
            record = json.loads(output.read_text())
            self.assertFalse(record["validated_native_success"])
            self.assertFalse(record["last_state"]["terminated"])
            self.assertTrue(record["controls"])
            self.assertIn("route ended", record["failure"])


if __name__ == "__main__":
    unittest.main()
