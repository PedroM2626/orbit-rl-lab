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
from project_sequence_route import project
from verify_sequences import saved_controls, verify
from trace_sequence import trace
from mario_rl.replay import ReplayController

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
    def test_saved_nozzle_is_preserved_by_search_projection_trace_and_feedback(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            document = json.loads(level.read_text())
            document["physics_profile"] = "sunshine"
            document["fludd"] = {
                "nozzle": "hover",
                "switchable": True,
                "start_with_spray": True,
                "water_max": 100,
            }
            level.write_text(json.dumps(document))
            self.assertTrue(
                navigate(
                    level,
                    "main",
                    route,
                    output,
                    secondary_nozzle="rocket",
                    modes=["walk"],
                    max_hops=3,
                )["success"]
            )
            self.assertEqual(
                json.loads(output.read_text())["secondary_nozzle"], "rocket"
            )
            self.assertEqual(verify(output, episodes=2)["successes"], 2)
            self.assertEqual(
                project(output, root / "projection.json")["source_secondary_nozzle"],
                "rocket",
            )
            path = root / "trace.npz"
            self.assertEqual(trace(output, path)["secondary_nozzle"], "rocket")
            with BatchEnv(level, variant="main", secondary_nozzle="rocket") as env:
                controller = ReplayController(path)
                try:
                    for step in range(180):
                        action = (
                            np.array([0.2, 0.1, 0, 0, 0, 0, 0, 0], np.float32)
                            if step < 3
                            else controller.action(step, env.observations[0], env=env)
                        )
                        env.step(action[None, :])
                        if env.terminated[0] or env.truncated[0]:
                            break
                    self.assertTrue(env.state()["success"])
                    self.assertEqual(controller.planner.secondary_nozzle, "rocket")
                finally:
                    controller.close()
            with self.assertRaisesRegex(ValueError, "Prefix secondary nozzle mismatch"):
                navigate(
                    level,
                    "main",
                    route,
                    root / "rejected.json",
                    prefix=output,
                    secondary_nozzle="hover",
                )

    def test_feedback_trace_recovers_real_input_drift_and_rejects_forged_success(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            navigate(level, "main", route, output, max_hops=2, horizon=90)
            path = root / "trace.npz"
            metadata = trace(output, path)
            self.assertEqual(
                metadata["kind"], "offline_feedback_regression_not_rl_data"
            )
            with BatchEnv(level, variant="main") as env:
                controller = ReplayController(path)
                try:
                    for step in range(180):
                        action = (
                            np.array([0.2, 0.1, 0, 0, 0], np.float32)
                            if step < 3
                            else controller.action(step, env.observations[0], env=env)
                        )
                        env.step(action[None, :])
                        if env.terminated[0] or env.truncated[0]:
                            break
                    self.assertTrue(env.state()["success"])
                    self.assertIsNotNone(controller.planner)
                finally:
                    controller.close()
            before = path.read_bytes()
            forged = json.loads(output.read_text())
            forged["controls"] = forged["controls"][:1]
            output.write_text(json.dumps(forged))
            with self.assertRaisesRegex(
                ValueError, "Source recording must reach native success"
            ):
                trace(output, path)
            self.assertEqual(before, path.read_bytes())

    def test_required_coin_cannot_be_skipped_and_survives_route_projection(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            document = json.loads(level.read_text())
            document["platforms"][0]["size"] = [28, 1, 8]
            document["collectibles"][0].update(
                position=[8, 0.5, 0], requires={"red_coins": 1}
            )
            document["collectibles"].append(
                {"id": "required", "kind": "red_coin", "position": [-5, 0.5, 0]}
            )
            level.write_text(json.dumps(document))
            route.write_text(
                json.dumps(
                    {
                        "waypoints": [[0, 0, 0], [-5, 0.5, 0], [8, 0.5, 0]],
                        "required_events": {
                            "1": [{"field": "collected", "id": "required"}]
                        },
                    }
                )
            )
            result = navigate(
                level, "main", route, output, body_offset=0, lookahead=20, max_hops=12,
                prefer_farthest=True,
            )
            self.assertTrue(result["success"])
            self.assertIn("required", result["collected"])
            record = json.loads(output.read_text())
            self.assertEqual(record["search_log"][0]["route_index"], 1)
            self.assertTrue(record["search_parameters"]["prefer_farthest"])
            projection = root / "projection.json"
            projected = project(output, projection)
            self.assertEqual(
                [e for events in projected["required_events"].values() for e in events],
                [{"field": "collected", "id": "required"}],
            )
            rerun = root / "rerun.json"
            self.assertTrue(
                navigate(
                    level,
                    "main",
                    projection,
                    rerun,
                    body_offset=0,
                    lookahead=20,
                    max_hops=12,
                )["success"]
            )
            self.assertEqual(verify(rerun, episodes=2)["successes"], 2)

    def test_character_selection_is_preserved_by_search_projection_and_replay(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            document = json.loads(level.read_text())
            document["physics_profile"] = "galaxy"
            level.write_text(json.dumps(document))
            result = navigate(
                level, "main", route, output, character="luigi", max_hops=2, horizon=90
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["avatar"]["base_character"], "luigi")
            self.assertEqual(json.loads(output.read_text())["character"], "luigi")
            report = verify(output, episodes=2)
            self.assertEqual(report["successes"], 2)
            self.assertTrue(report["expected_steps_match"])
            self.assertEqual(
                project(output, root / "projection.json")["source_character"], "luigi"
            )
            with self.assertRaisesRegex(ValueError, "Prefix character mismatch"):
                navigate(
                    level,
                    "main",
                    route,
                    root / "rejected.json",
                    prefix=output,
                    character="mario",
                )

    def test_explicit_optional_collectible_is_required_by_the_recording(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, direct_route, direct = self.fixture(root)
            document = json.loads(level.read_text())
            document["collectibles"].append(
                {"id": "bonus", "kind": "coin", "position": [-3, 0.5, 0]}
            )
            level.write_text(json.dumps(document))
            navigate(level, "main", direct_route, direct, max_hops=4)
            premature = json.loads(direct.read_text())
            self.assertNotIn("required_collected", premature)

            required_route = root / "two-targets.json"
            required_route.write_text(json.dumps({
                "waypoints": [[0, 0, 0], [-3, 0.5, 0], [4, 0.5, 0]],
                "required_events": {"1": [{"field": "collected", "id": "bonus"}]},
            }))
            accepted = root / "accepted.json"
            navigate(level, "main", required_route, accepted, body_offset=0, max_hops=12)
            self.assertEqual(json.loads(accepted.read_text())["required_collected"], ["bonus"])
            projected = project(accepted, root / "projected.json")
            self.assertEqual(
                [e for events in projected["required_events"].values() for e in events],
                [{"field": "collected", "id": "bonus"}],
            )

            premature.pop("route_sha256")
            premature["required_collected"] = ["bonus"]
            direct.write_text(json.dumps(premature))
            with self.assertRaisesRegex(ValueError, "misses required collected"):
                project(direct, root / "premature-projection.json")
            rejected = root / "rejected.json"
            with self.assertRaisesRegex(RuntimeError, "before required route events: bonus"):
                navigate(level, "main", required_route, rejected, prefix=direct)
            result = json.loads(rejected.read_text())
            self.assertFalse(result["validated_native_success"])
            self.assertTrue(result["last_state"]["success"])

    def test_prefix_keeps_its_simulation_seed_and_projection_requires_native_success(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, route, output = self.fixture(root)
            self.assertTrue(
                navigate(level, "main", route, output, seed=11, max_hops=2, horizon=90)[
                    "success"
                ]
            )
            record = json.loads(output.read_text())
            self.assertEqual(record["simulation_seed"], 11)
            with self.assertRaisesRegex(ValueError, "simulation seed mismatch"):
                navigate(
                    level, "main", route, root / "rejected.json", prefix=output, seed=12
                )
            projection = root / "projection.json"
            result = project(output, projection, seed=11, spacing=1)
            self.assertGreaterEqual(len(result["waypoints"]), 2)
            self.assertEqual(result["body_offset"], 0)
            self.assertEqual(len(result["native_frames"]), len(result["waypoints"]))
            previous = projection.read_bytes()
            record["controls"] = record["controls"][:1]
            forged = root / "partial.json"
            forged.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "does not reach native success"):
                project(forged, projection, seed=11)
            self.assertEqual(projection.read_bytes(), previous)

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
