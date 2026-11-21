"""Local-gravity geometry proposals and actual native full-start traversal."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from gravity_navigation import GravitySurfaceGraph, tangent_frames
from surface_navigation import world_geometry
from plan_gravity_course import navigate
from mario_rl import BatchEnv
from mario_rl.env import _bind, _find_library

try:
    READY = hasattr(_bind(_find_library(None)), "mrl_sample_gravity")
except (FileNotFoundError, OSError):
    READY = False


def planet():
    return {
        "schema_version": 1,
        "id": "planet",
        "name": "Native local-gravity course",
        "physics_profile": "galaxy",
        "spawn": {"position": [0, 8.45, 0]},
        "bounds": {"min": [-20] * 3, "max": [20] * 3},
        "gravity_fields": [
            {
                "id": "gravity",
                "kind": "point",
                "center": [0, 0, 0],
                "strength": 28,
                "radius": 30,
            }
        ],
        "platforms": [
            {"id": "sphere", "shape": "sphere", "radius": 8, "position": [0, 0, 0]}
        ],
        "variants": [{"id": "main", "goal_star": "goal"}],
        "default_variant": "main",
        "collectibles": [
            {"id": "goal", "kind": "star", "position": [8.45, 0, 0], "radius": 0.7}
        ],
    }


class GravityGraph(unittest.TestCase):
    def test_future_assembly_geometry_is_only_a_proposal_and_keeps_input_unchanged(
        self,
    ):
        from copy import deepcopy

        mesh = {
            "id": "part",
            "position": [5, 0, 0],
            "vertices": [[0, 0, 0], [0, 0, 1], [1, 0, 0]],
            "triangles": [[0, 1, 2]],
            "assembly": {"home_offset": [20, 0, 0]},
        }
        document = {"meshes": [mesh]}
        state = {
            "mesh_poses": {"part": {"position": [25, 0, 0], "rotation": [0, 0, 0, 1]}}
        }
        before = deepcopy((document, state))
        live, _ = world_geometry(document, "main", state)
        future, _ = world_geometry(document, "main", state, assembly_targets=True)
        np.testing.assert_allclose(live[0, 0], [25, 0, 0])
        np.testing.assert_allclose(future[0, 0], [5, 0, 0])
        self.assertEqual((document, state), before)

    def test_control_frames_match_native_at_all_six_axis_poles(self):
        ups = np.vstack([np.eye(3), -np.eye(3)])
        right, forward = tangent_frames(ups)
        np.testing.assert_allclose(np.sum(right * ups, axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.sum(forward * ups, axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.cross(right, ups), forward)
        np.testing.assert_allclose(right[0], [0, 0, 1])
        np.testing.assert_allclose(forward[0], [0, 1, 0])

    def test_sideways_gravity_samples_walls_and_finds_a_jump_portal(self):
        tri, safe = world_geometry(
            {
                "platforms": [
                    {"id": "a", "position": [-0.5, 0, 0], "size": [1, 3, 3]},
                    {"id": "b", "position": [-0.5, 0, 5], "size": [1, 3, 3]},
                ]
            },
            "main",
        )
        graph = GravitySurfaceGraph(
            tri, safe, lambda p: np.tile([-28.0, 0, 0], (len(p), 1)), cell=0.75
        )
        self.assertTrue((graph.points[:, 0] > 0).all())
        route = graph.route([0.45, 0, 0], [0.45, 0, 5])
        self.assertTrue(any(p["jump"] for p in route))

    def test_radial_route_changes_up_and_invalid_sampler_is_rejected(self):
        tri, safe = world_geometry(planet(), "main")
        sample = (
            lambda p: -28 * p / np.maximum(np.linalg.norm(p, axis=1)[:, None], 1e-6)
        )
        graph = GravitySurfaceGraph(tri, safe, sample, cell=1.5)
        route = graph.route([0, 8.45, 0], [8.45, 0, 0])
        self.assertGreater(len(route), 2)
        self.assertLess(
            graph.ups[graph.nearest([0, 8.45, 0])].dot(
                graph.ups[graph.nearest([8.45, 0, 0])]
            ),
            0.2,
        )
        for bad in (lambda p: np.zeros((1, 2)), lambda p: np.full_like(p, np.nan)):
            with self.assertRaises(ValueError):
                GravitySurfaceGraph(tri, safe, bad)
        with self.assertRaises(ValueError):
            GravitySurfaceGraph(tri, safe, sample, sample_budget=2)


@unittest.skipUnless(READY, "needs native motion/gravity API")
class NativeGravityRoute(unittest.TestCase):
    def test_explicit_milestone_never_claims_course_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "planet.json"
            output = Path(folder) / "controls.json"
            document = planet()
            document["variants"] = [{"id": "main"}]
            document["collectibles"] = []
            level.write_text(json.dumps(document), encoding="utf8")
            with contextlib.redirect_stdout(io.StringIO()):
                result = navigate(level, "main", output, target=[0, 8.45, 0])
            self.assertFalse(result["success"])
            recording = json.loads(output.read_text(encoding="utf8"))
            self.assertTrue(recording["milestone_reached"])
            self.assertEqual(recording["status"], "milestone")
            self.assertFalse(recording["validated_native_success"])

    def test_exhausted_search_saves_an_incomplete_full_start_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "planet.json"
            output = Path(folder) / "controls.json"
            level.write_text(json.dumps(planet()), encoding="utf8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(
                RuntimeError
            ):
                navigate(level, "main", output, cell=1.5, max_hops=1)
            recording = json.loads(output.read_text(encoding="utf8"))
            self.assertFalse(recording["validated_native_success"])
            self.assertFalse(recording["milestone_reached"])
            self.assertGreater(len(recording["controls"]), 0)
            self.assertEqual(recording["steps"], len(recording["controls"]))
            self.assertEqual(recording["last_state"]["steps"], recording["steps"])

    def test_full_spawn_search_and_eight_replays_collect_star_with_rotating_up(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "planet.json"
            output = Path(folder) / "controls.json"
            level.write_text(json.dumps(planet()), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                result = navigate(level, "main", output, cell=1.5, max_hops=30)
            self.assertTrue(result["success"])
            self.assertGreater(result["up"][0], 0.9)
            recording = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(recording["validated_native_success"])
            with BatchEnv(level, variant="main", num_envs=8) as env:
                for action in recording["controls"]:
                    env.step(
                        np.repeat(np.asarray(action, np.float32)[None, :], 8, axis=0)
                    )
                for i in range(8):
                    self.assertTrue(env.state(i)["success"])
                    self.assertEqual(env.state(i)["stars"], 1)


if __name__ == "__main__":
    unittest.main()
