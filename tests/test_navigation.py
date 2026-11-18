"""Collision-route and recording contracts; no game assets or demonstrations."""

from pathlib import Path
import struct
import os
import sys
import unittest
import json
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from ds_player_params import from_overlay
from surface_navigation import SurfaceGraph, world_geometry
from verify_sequences import saved_controls
from sm64_player_params import from_source
from plan_course import goal_route, HopSearch
from mario_rl import BatchEnv
from mario_rl.env import _find_library

try:
    NATIVE_READY = _find_library(None).is_file()
except FileNotFoundError:
    NATIVE_READY = False


class PlayerParameters(unittest.TestCase):
    @unittest.skipUnless(
        Path(
            os.environ.get("MARIO_RL_SM64_SOURCE", ROOT / "local_assets/sm64_source")
        ).is_dir(),
        "needs a local SM64 source checkout",
    )
    def test_n64_triple_has_no_speed_bonus_and_the_landing_window_differs_from_ds(self):
        p, gravity, evidence = from_source(
            os.environ.get("MARIO_RL_SM64_SOURCE", ROOT / "local_assets/sm64_source")
        )
        np.testing.assert_allclose(p["jump_speeds"], [12.6, 15.6, 20.7])
        self.assertEqual(p["jump_run_factors"], [0.25, 0.25, 0])
        self.assertEqual(p["combo_seconds"], 5 / 30)
        self.assertAlmostEqual(p["long_jump_forward"], 14.4)
        self.assertEqual(gravity, 36)
        self.assertEqual(len(evidence["files"]), 3)

    def test_ds_table_is_unique_scaled_and_combines_source_landing_and_long_jump_rules(
        self,
    ):
        data = b"prefix" + struct.pack("<3i", 42 << 12, 52 << 12, 69 << 12) + b"suffix"
        p, gravity, evidence = from_overlay(data)
        self.assertEqual(evidence["jump_table_offset"], 6)
        np.testing.assert_allclose(p["jump_speeds"], [12.6, 15.6, 20.7])
        self.assertEqual(gravity, 36)
        self.assertEqual(p["long_jump_gravity_scale"], 0.5)
        self.assertEqual(p["combo_seconds"], 8 / 30)
        self.assertTrue(p["combo_from_landing"])
        twice, g2, _ = from_overlay(data, 20)
        np.testing.assert_allclose(twice["jump_speeds"], np.array(p["jump_speeds"]) * 2)
        self.assertEqual(g2, gravity * 2)
        for invalid in (b"", data + data):
            with self.assertRaises(ValueError):
                from_overlay(invalid)


class Navigation(unittest.TestCase):
    def test_airborne_goal_below_a_roof_is_approached_from_inside_the_room(self):
        tri, safe = world_geometry(
            {
                "platforms": [
                    {"id": "floor", "position": [0, -0.5, 0], "size": [6, 1, 6]},
                    {"id": "roof", "position": [0, 2.5, 0], "size": [4, 0.3, 4]},
                ]
            },
            "main",
        )
        graph = SurfaceGraph(tri, safe, cell=0.75)
        route = goal_route(graph, [0, 0.5, 0], [0, 1.9, 0])
        self.assertLess(route[-1]["position"][1], 1)

    def test_routes_jump_across_a_gap_and_reject_an_unreachable_high_platform(self):
        document = {
            "platforms": [
                {"id": "a", "position": [0, -0.5, 0], "size": [3, 1, 3]},
                {"id": "b", "position": [5, 1.5, 0], "size": [3, 1, 3]},
                {"id": "too_high", "position": [0, 30, 0], "size": [3, 1, 3]},
            ]
        }
        tri, safe = world_geometry(document, "main")
        graph = SurfaceGraph(tri, safe, cell=0.75)
        route = graph.route([0, 0.5, 0], [5, 2.5, 0])
        self.assertTrue(any(node["jump"] for node in route))
        with self.assertRaises(ValueError):
            graph.route([0, 0.5, 0], [0, 31, 0])

    def test_death_planes_do_not_supply_standing_nodes_and_low_arcs_fit_under_a_ceiling(
        self,
    ):
        document = {
            "meshes": [
                {
                    "id": "death",
                    "vertices": [[-5, -10, -5], [5, -10, -5], [5, -10, 5]],
                    "triangles": [[0, 2, 1]],
                    "surfaces": ["SM64DS_CLPS_0_DEATH_PLANE"],
                }
            ],
            "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [4, 1, 4]}],
        }
        tri, safe = world_geometry(document, "main")
        graph = SurfaceGraph(tri, safe, jump_modes=[(16, 25, 10), (6, 12.5, 15)])
        self.assertTrue((graph.points[:, 1] > -1).all())
        arcs = list(graph.arcs(np.array([0.0, 0.5, 0]), np.array([8.0, 0.5, 0])))
        self.assertEqual(len(arcs), 2)
        self.assertGreater(arcs[0][:, 1].max(), arcs[1][:, 1].max() + 3)


class SavedControls(unittest.TestCase):
    def test_continuous_recordings_preserve_five_and_eight_column_controls(self):
        for columns in (5, 8):
            a = np.zeros((3, columns), np.float32)
            a[:, 0] = [0.1, -0.7, 1]
            np.testing.assert_array_equal(
                saved_controls({"hold": 1, "controls": a.tolist()}), a
            )
        self.assertEqual(
            saved_controls({"preset": "compact21", "hold": 4, "actions": [0, 1]}).shape,
            (2, 5),
        )

    def test_malformed_or_ambiguous_controls_are_rejected(self):
        for recording in (
            {"hold": 1, "controls": []},
            {"hold": 1, "controls": [[0] * 6]},
            {"hold": 1, "controls": [[0, 0, float("nan"), 0, 0]]},
            {"hold": 1, "controls": [[0, 0, 2, 0, 0]]},
            {"hold": 1, "controls": [[0] * 5], "actions": [0]},
            {"hold": 0, "controls": [[0] * 5]},
            {"preset": "compact21", "hold": 1, "actions": [0.5]},
            {"preset": "compact21", "hold": 1, "actions": [999]},
        ):
            with self.subTest(recording=recording), self.assertRaises(ValueError):
                saved_controls(recording)


@unittest.skipUnless(NATIVE_READY, "needs a built native library")
class NativeHop(unittest.TestCase):
    def test_search_leaves_the_source_unchanged_and_its_controls_collect_an_airborne_goal(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "room.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "room",
                        "name": "Native search isolation",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-10, -10, -10], "max": [10, 10, 10]},
                        "platforms": [
                            {"id": "floor", "position": [0, -0.5, 0], "size": [8, 1, 8]}
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [0, 2, 0],
                                "radius": 0.3,
                            }
                        ],
                        "variants": [
                            {"id": "main", "name": "Main", "goal_star": "goal"}
                        ],
                        "default_variant": "main",
                    }
                )
            )
            with BatchEnv(level, variant="main") as source:
                source.step(np.zeros((1, 5), np.float32))
                before = source.state()
                search = HopSearch(level, "main")
                try:
                    with source.snapshot() as snapshot:
                        result = search.choose(snapshot, [0, 2, 0], horizon=60)
                    self.assertEqual(before, source.state())
                    self.assertTrue(result[1]["success"])
                    for control in result[0]:
                        source.step(control[None, :])
                    self.assertTrue(source.state()["success"])
                finally:
                    search.close()


if __name__ == "__main__":
    unittest.main()
