"""Collision-route and recording contracts; no game assets or demonstrations."""

from pathlib import Path
import contextlib
import copy
import io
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
from surface_navigation import SurfaceGraph, TriangleQuery, world_geometry
from verify_sequences import saved_controls
from sm64_player_params import from_source
from plan_course import goal_route, HopSearch, geometry_changed, mission_targets, plan
from mario_rl import BatchEnv
from mario_rl.env import _find_library

try:
    NATIVE_READY = _find_library(None).is_file()
except FileNotFoundError:
    NATIVE_READY = False


class CloudNavigation(unittest.TestCase):
    def test_cloud_proposals_pass_upward_but_keep_descending_obstacles_and_scale(self):
        document = {
            "meshes": [
                {
                    "id": "cloud",
                    "vertices": [[-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1]],
                    "triangles": [[0, 2, 1], [0, 3, 2]],
                    "motion": {"ride_cloud": {"unit_scale": 0.01, "water_radius": 3}},
                }
            ]
        }
        state = {
            "mesh_poses": {
                "cloud": {
                    "position": [0, 0, 0],
                    "rotation": [0, 0, 0, 1],
                    "scale": [3, 1, 3],
                }
            }
        }
        triangles, safe, one_way = world_geometry(
            document, "", state, include_one_way=True
        )
        self.assertTrue(safe.all() and one_way.all())
        np.testing.assert_allclose(triangles.max(axis=(0, 1)), [3, 1, 3])
        path = np.array([[2.1, 0, 0.1], [2.1, 2, 0.1]])
        query = TriangleQuery(triangles, one_way=one_way)
        self.assertTrue(query.path_clear(path))
        self.assertFalse(query.path_clear(path[::-1]))
        self.assertFalse(TriangleQuery(triangles).path_clear(path))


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
    def test_chunked_collision_checks_the_late_segments_and_caps_unusable_flights(self):
        triangles, safe = world_geometry(
            {
                "platforms": [
                    {"id": "floor", "position": [0, -0.5, 0], "size": [8, 1, 8]},
                    {"id": "wall", "position": [20, 4, 0], "size": [0.5, 8, 8]},
                ]
            },
            "main",
        )
        graph = SurfaceGraph(
            triangles, safe, cell=1, max_drop=100, jump_modes=[(1, 0.5, 10)]
        )
        path = np.column_stack([np.linspace(0, 30, 61), np.ones(61), np.zeros(61)])
        self.assertFalse(graph.path_clear(path))
        self.assertFalse(graph._path_clear_chunk(path))
        arcs = list(graph.arcs(np.array([0.0, 1, 0]), np.array([0.0, -50, 0])))
        # Keep the ordinary-gravity fall, reject the >6 s low-gravity proposal.
        self.assertEqual(len(arcs), 1)
        self.assertEqual(arcs[0][:, 1].max(), 1)

    def test_sampling_bounds_keep_collision_outside_the_search_region(self):
        document = {
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [8, 1, 8]},
                {"id": "remote", "position": [30, -0.5, 0], "size": [8, 1, 8]},
                {"id": "wall", "position": [3, 4, 0], "size": [0.5, 8, 8]},
            ]
        }
        triangles, safe = world_geometry(document, "main")
        bounds = np.array([[-2, -1, -2], [2, 3, 2]])
        graph = SurfaceGraph(triangles, safe, cell=1, sample_bounds=bounds)
        self.assertTrue((graph.points >= bounds[0]).all())
        self.assertTrue((graph.points <= bounds[1]).all())
        self.assertEqual(len(graph.triangles), len(triangles))
        self.assertFalse(graph.path_clear([[0, 0.5, 0], [4, 0.5, 0]]))
        with self.assertRaisesRegex(ValueError, "Sampling bounds"):
            SurfaceGraph(triangles, safe, sample_bounds=[[1, 1, 1], [0, 0, 0]])

    def test_vanish_geometry_tracks_native_form_and_cap_expiry(self):
        document = {
            "meshes": [
                {
                    "id": "walls",
                    "vertices": [[0, 0, 0], [0, 2, 0], [0, 0, 2], [0, 2, 2]],
                    "triangles": [[0, 1, 2], [1, 3, 2]],
                    "surfaces": ["SM64DS_CLPS_3_VANISH_CAP_WALL", "SURFACE_DEFAULT"],
                }
            ]
        }
        solid = {"avatar": {"character": "luigi", "power": "none", "vanish_seconds": 0}}
        phased = {
            "avatar": {"character": "luigi", "power": "vanish", "vanish_seconds": 0}
        }
        self.assertEqual(len(world_geometry(document, "main", solid)[0]), 2)
        self.assertEqual(len(world_geometry(document, "main", phased)[0]), 1)
        self.assertTrue(geometry_changed(solid, phased))
        cap = {"avatar": {"character": "luigi", "power": "none", "vanish_seconds": -1}}
        self.assertEqual(len(world_geometry(document, "main", cap)[0]), 1)
        self.assertTrue(geometry_changed(cap, solid))
        ticking = copy.deepcopy(cap)
        ticking["avatar"]["vanish_seconds"] = 3
        self.assertFalse(geometry_changed(cap, ticking))
        document["meshes"][0]["surfaces"][0] = "SURFACE_DRILLABLE"
        drill = {"avatar": {"power": "drill", "ability_seconds": 1}}
        self.assertEqual(len(world_geometry(document, "main", drill)[0]), 1)
        drill["avatar"]["ability_seconds"] = 0
        self.assertEqual(len(world_geometry(document, "main", drill)[0]), 2)
        document["meshes"][0]["surfaces"][0] = "SURFACE_BULB"
        self.assertEqual(len(world_geometry(document, "main", solid)[0]), 1)
        self.assertEqual(
            len(world_geometry(document, "main", {"avatar": {"power": "bulb"}})[0]), 2
        )

    def test_invisible_lift_collision_is_retained_but_non_solid_assembly_is_excluded(
        self,
    ):
        document = {
            "meshes": [
                {
                    "id": "lift",
                    "vertices": [[0, 0, 0], [0, 0, 1], [1, 0, 0]],
                    "triangles": [[0, 1, 2]],
                }
            ]
        }
        triangles, _ = world_geometry(
            document, "main", {"hidden_meshes": ["lift"], "non_solid_meshes": []}
        )
        self.assertEqual(len(triangles), 1)
        with self.assertRaisesRegex(ValueError, "No collision triangles"):
            world_geometry(document, "main", {"non_solid_meshes": ["lift"]})

    def test_prerequisites_filter_unspawned_expired_and_wrong_counter_coins(self):
        goal = {
            "id": "goal",
            "kind": "star",
            "position": [0, 1, 0],
            "requires": {"coins": 3},
        }
        document = {
            "collectibles": [goal]
            + [
                {"id": name, "kind": kind, "position": [i, 1, 0]}
                for i, (name, kind) in enumerate(
                    [
                        ("red", "red_coin"),
                        ("blue", "blue_coin"),
                        ("hidden", "coin"),
                        ("expired", "coin"),
                        ("collected", "coin"),
                        ("yellow", "coin"),
                    ]
                )
            ]
        }
        state = {
            "position": [0, 1, 0],
            "coins": 1,
            "spawned_collectibles": ["red", "blue", "expired", "collected", "yellow"],
            "expired_collectibles": ["expired"],
            "collected": ["collected"],
        }
        self.assertEqual(
            [item["id"] for item in mission_targets(document, "main", goal, state)],
            ["red", "yellow"],
        )
        state["coins"] = 3
        state["collectible_positions"] = {"goal": [9, 1, 0]}
        self.assertEqual(
            mission_targets(document, "main", goal, state)[0]["position"], [9, 1, 0]
        )
        goal["requires"] = {"enemy_kills": 1}
        with self.assertRaisesRegex(ValueError, "Unsupported mission prerequisites"):
            mission_targets(document, "main", goal, state)

    def test_native_pose_changes_ignore_quaternion_sign_but_detect_collision_changes(
        self,
    ):
        before = {
            "mesh_poses": {"lift": {"position": [0, 0, 0], "rotation": [0, 0, 0, 1]}}
        }
        after = copy.deepcopy(before)
        after["mesh_poses"]["lift"]["rotation"][-1] = -1
        self.assertFalse(geometry_changed(before, after))
        after["mesh_poses"]["lift"]["position"][0] = 1
        self.assertTrue(geometry_changed(before, after))
        after = copy.deepcopy(before)
        after["hidden_meshes"] = ["lift"]
        self.assertTrue(geometry_changed(before, after))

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
    def test_frontier_search_boards_a_triggered_lift_before_a_complete_route_exists(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "lift.json", root / "sequence.json"
            vertices = [
                [x, y, z] for x in (-1.5, 1.5) for y in (-0.5, 0.5) for z in (-1.5, 1.5)
            ]
            triangles = [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "board_lift",
                        "name": "Board the lift",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-25, -20, -20], "max": [30, 40, 20]},
                        "gravity": {"mode": "uniform", "vector": [0, -28, 0]},
                        "platforms": [
                            {
                                "id": "start",
                                "position": [0, -0.5, 0],
                                "size": [8, 1, 5],
                            },
                            {"id": "top", "position": [12, 12, 0], "size": [3, 1, 4]},
                        ],
                        "meshes": [
                            {
                                "id": "lift",
                                "position": [7, -0.5, 0],
                                "vertices": vertices,
                                "triangles": triangles,
                                "motion": {
                                    "kind": "ping_pong",
                                    "axis": [0, 1, 0],
                                    "speed": 0,
                                    "path": [[7, -0.5, 0], [7, 9.5, 0]],
                                    "path_speed": 2,
                                    "path_once": True,
                                    "trigger_delay": 0.25,
                                },
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [12, 13, 0],
                                "radius": 0.6,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "No collision-clear route"):
                plan(level, "main", root / "no_frontier.json", cell=0.75, max_replans=0)
            state = plan(level, "main", output, cell=0.75, max_hops=60, frontiers=True)
            self.assertTrue(state["success"])
            recording = json.loads(output.read_text())
            self.assertTrue(recording["frontier_search"])
            self.assertTrue(
                any(r["reason"].startswith("wait") for r in recording["replans"])
            )
            with BatchEnv(level, variant="main", num_envs=8) as env:
                for control in saved_controls(recording):
                    env.step(np.repeat(control[None, :], 8, axis=0))
                for index in range(8):
                    replay = env.state(index)
                    self.assertTrue(replay["success"])
                    self.assertEqual(replay["steps"], recording["steps"])
                    self.assertGreater(replay["mesh_poses"]["lift"]["position"][1], 5)

    def test_airborne_star_can_be_collected_without_a_floor_within_six_metres(self):
        from verify_sequences import verify

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "level.json", root / "sequence.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "far_pickup",
                        "name": "Far pickup",
                        "spawn": {"position": [-2, 0.45, 0]},
                        "bounds": {"min": [-30, -20, -20], "max": [30, 30, 20]},
                        "gravity": {"mode": "uniform", "vector": [0, -28, 0]},
                        "platforms": [
                            {
                                "id": "launch",
                                "position": [-5, -0.5, 0],
                                "size": [10, 1, 4],
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [10, 1, 0],
                                "radius": 0.6,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            self.assertTrue(
                plan(level, "main", output, cell=0.75, max_hops=20)["success"]
            )
            replay = verify(output, 8)
            self.assertEqual(replay["successes"], 8)
            self.assertTrue(replay["expected_steps_match"])

    def test_sunshine_long_drop_is_a_search_proposal_and_requires_native_landing(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "drop.json", root / "controls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "drop_search",
                        "name": "Long downward route",
                        "physics_profile": "sunshine",
                        "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
                        "spawn": {"position": [0, 20.45, 0]},
                        "bounds": {"min": [-30, -20, -30], "max": [40, 50, 30]},
                        "platforms": [
                            {
                                "id": "ledge",
                                "position": [0, 19.5, 0],
                                "size": [4, 1, 6],
                            },
                            {
                                "id": "landing",
                                "position": [10, -0.5, 0],
                                "size": [10, 1, 8],
                            },
                        ],
                        "collectibles": [
                            {"id": "goal", "kind": "star", "position": [9, 0.5, 0]}
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "No collision-clear route"):
                plan(
                    level,
                    "main",
                    root / "limited.json",
                    cell=1,
                    max_drop=10,
                    max_replans=0,
                )
            self.assertTrue(plan(level, "main", output, cell=1, max_hops=20)["success"])
            record = json.loads(output.read_text())
            self.assertEqual(record["max_proposed_drop"], 60)
            with BatchEnv(level, variant="main") as env:
                for action in saved_controls(record):
                    env.step(action[None, :])
                self.assertTrue(env.state()["success"])

    def test_sunshine_search_switches_to_hover_spends_water_and_crosses_a_wide_gap(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "hover.json", root / "controls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "hover_search",
                        "name": "Hover gap",
                        "physics_profile": "sunshine",
                        "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
                        "spawn": {"position": [2, 0.45, 0]},
                        "bounds": {"min": [-30, -20, -30], "max": [60, 40, 30]},
                        "platforms": [
                            {"id": "left", "position": [0, -0.5, 0], "size": [8, 1, 8]},
                            {
                                "id": "right",
                                "position": [24, -0.5, 0],
                                "size": [8, 1, 8],
                            },
                        ],
                        "fludd": {
                            "nozzle": "hover",
                            "switchable": True,
                            "start_with_spray": True,
                            "water_max": 100,
                            "nozzles": {
                                "hover": {
                                    "max_active_seconds": 3,
                                    "drain_fraction_per_second": 0.012,
                                }
                            },
                        },
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [22, 0.5, 0],
                                "radius": 0.4,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            with BatchEnv(level, variant="main") as source:
                source.step(np.zeros((1, 5), np.float32))
                before = source.state()
                search = HopSearch(
                    level, "main", modes=["single", "triple", "backflip", "long"]
                )
                try:
                    with source.snapshot() as snapshot:
                        self.assertIsNone(
                            search.choose(
                                snapshot,
                                [22, 0.5, 0],
                                horizon=240,
                                collectible_id="goal",
                            )
                        )
                    self.assertEqual(source.state(), before)
                finally:
                    search.close()
            state = plan(
                level, "main", output, cell=1, max_hops=30, portal_candidates=12
            )
            self.assertTrue(state["success"])
            self.assertEqual(state["nozzle"], "hover")
            self.assertGreater(state["water"], 90)
            self.assertLess(state["water"], 99)
            recording = json.loads(output.read_text())
            controls = saved_controls(recording)
            self.assertEqual(controls.shape[1], 8)
            self.assertTrue((controls[:, 6] > 0.5).any())
            self.assertTrue((controls[:, 4] > 0.5).any())
            with BatchEnv(level, variant="main", num_envs=2, seed=23) as env:
                for action in controls:
                    env.step(np.repeat(action[None, :], 2, axis=0))
                for index in range(2):
                    self.assertTrue(env.state(index)["success"])
                    self.assertAlmostEqual(
                        env.state(index)["water"], state["water"], places=4
                    )

    def test_luigi_collects_a_linked_flower_then_phases_through_its_tagged_wall(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "flower.json", root / "controls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "flower_gate",
                        "name": "Luigi flower gate",
                        "physics_profile": "mario64_ds",
                        "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
                        "spawn": {"position": [-8, 0.45, 0]},
                        "bounds": {"min": [-20, -10, -20], "max": [20, 30, 20]},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [24, 1, 6],
                            }
                        ],
                        "meshes": [
                            {
                                "id": "gate",
                                "vertices": [
                                    [0, -2, -10],
                                    [0, 20, -10],
                                    [0, 20, 10],
                                    [0, -2, 10],
                                ],
                                "triangles": [[0, 1, 2], [0, 2, 3]],
                                "surfaces": ["SM64DS_CLPS_3_VANISH_CAP_WALL"] * 2,
                            }
                        ],
                        "breakables": [
                            {
                                "id": "block",
                                "kind": "box",
                                "position": [-6, 1, 0],
                                "size": [1, 1, 1],
                                "attack": "any",
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "flower",
                                "kind": "power_flower",
                                "position": [-6, 1, 0],
                                "spawn": {
                                    "trigger": "breakable",
                                    "source": "block",
                                    "at": "source",
                                },
                            },
                            {"id": "goal", "kind": "star", "position": [4, 0.5, 0]},
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            state = plan(
                level,
                "main",
                output,
                character="luigi",
                via_collectibles=["flower"],
                cell=1,
                max_hops=20,
            )
            self.assertTrue(state["success"])
            self.assertIn("block", state["broken_breakables"])
            self.assertIn("flower", state["collected"])
            record = json.loads(output.read_text())
            self.assertEqual(record["via_collectibles"], ["flower"])
            self.assertTrue(
                any(r["reason"] == "native_ability_changed" for r in record["replans"]),
                repr((record["replans"], state["avatar"])),
            )
            with BatchEnv(
                level, variant="main", character="luigi", num_envs=2, seed=13
            ) as env:
                for action in saved_controls(record):
                    env.step(np.repeat(action[None, :], 2, axis=0))
                for index in range(2):
                    replay = env.state(index)
                    self.assertTrue(replay["success"])
                    self.assertIn("flower", replay["collected"])
                    self.assertIn("block", replay["broken_breakables"])

    def test_long_jump_uses_the_native_coyote_window_on_a_narrow_ledge(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "ledge.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "coyote",
                        "name": "Narrow ledge launch",
                        "physics_profile": "mario64_ds",
                        "player_physics": {
                            "run_speed": 9.6,
                            "long_jump_speed": 9,
                            "long_jump_forward": 18,
                            "long_jump_multiplier": 1.5,
                            "long_jump_gravity_scale": 0.5,
                            "long_jump_preserve_speed": True,
                        },
                        "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-20, -15, -20], "max": [20, 20, 20]},
                        "meshes": [
                            {
                                "id": "ledge",
                                "vertices": [
                                    [-0.8, 0, -2],
                                    [0.8, 0, -2],
                                    [0.8, 0, 2],
                                    [-0.8, 0, 2],
                                ],
                                "triangles": [[0, 2, 1], [0, 3, 2]],
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [4.5, 1.5, 0],
                                "radius": 0.4,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            with BatchEnv(level, variant="main") as source:
                source.step(np.zeros((1, 5), np.float32))
                before = source.state()
                search = HopSearch(level, "main", modes=["long"])
                native_step = search.env.step
                previous_jump = np.zeros(len(search.specs))
                airborne_launches = set()

                def observe_launch(actions):
                    airborne = search.env.observations[:, 12] < 0.5
                    jump_edge = (actions[:, 2] > 0.5) & (previous_jump <= 0.5)
                    previous_jump[:] = actions[:, 2]
                    result = native_step(actions)
                    vertical = result[0][:, 4] * 20
                    for index in np.flatnonzero(
                        airborne & jump_edge & (vertical > 6) & (vertical < 10)
                    ):
                        airborne_launches.add(search.specs[index])
                    return result

                search.env.step = observe_launch
                try:
                    with source.snapshot() as snapshot:
                        controls, info = search.choose(
                            snapshot, [4.5, 1.5, 0], horizon=150
                        )
                    self.assertTrue(info["success"])
                    self.assertIn(info["candidate"], airborne_launches)
                    self.assertEqual(source.state(), before)
                    for action in controls:
                        source.step(action[None, :])
                    self.assertTrue(source.state()["success"])
                finally:
                    search.close()

    def test_mission_executes_native_pound_triggers_and_collects_their_spawned_coins(
        self,
    ):
        for trigger in ("switch", "breakable"):
            with self.subTest(
                trigger=trigger
            ), tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
                io.StringIO()
            ):
                root = Path(folder)
                level, output = root / "trigger.json", root / "controls.json"
                family = "switches" if trigger == "switch" else "breakables"
                field = (
                    "activated_switches" if trigger == "switch" else "broken_breakables"
                )
                actor = {"id": "source", "position": [3, 0.3, 0]}
                actor.update(
                    {"kind": "ground_pound", "radius": 0.8}
                    if trigger == "switch"
                    else {"kind": "box", "size": [1, 0.6, 1]}
                )
                if trigger == "breakable":
                    actor["position"][
                        1
                    ] = 4.3  # An airborne box requires a raised pound.
                level.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "id": "trigger",
                            "name": "Spawned coin mission",
                            "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                            "spawn": {"position": [0, 0.45, 0]},
                            "bounds": {"min": [-20, -10, -20], "max": [20, 20, 20]},
                            "platforms": [
                                {
                                    "id": "floor",
                                    "position": [0, -0.5, 0],
                                    "size": [16, 1, 10],
                                }
                            ],
                            family: [actor],
                            "collectibles": [
                                {
                                    "id": "coins",
                                    "kind": "coin",
                                    "position": [8, 0.5, 0],
                                    "value": 5,
                                    "spawn": {
                                        "trigger": trigger,
                                        "source": "source",
                                        "at": "authored",
                                    },
                                },
                                {
                                    "id": "goal",
                                    "kind": "star",
                                    "position": [-6, 0.5, 0],
                                    "requires": {"coins": 5},
                                    "spawn": {
                                        "trigger": "requirements",
                                        "at": "player",
                                    },
                                },
                            ],
                            "variants": [{"id": "main", "goal_star": "goal"}],
                        }
                    )
                )
                state = plan(level, "main", output, cell=1, max_hops=20)
                self.assertTrue(state["success"])
                self.assertEqual(state["coins"], 5)
                self.assertIn("source", state[field])
                record = json.loads(output.read_text())
                with BatchEnv(level, variant="main") as env:
                    for action in saved_controls(record):
                        env.step(action[None, :])
                    self.assertTrue(env.state()["success"])
                    self.assertIn("source", env.state()[field])

    def test_coin_mission_collects_airborne_prerequisites_before_approaching_the_star(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "coins.json", root / "controls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "coins",
                        "name": "Required coin mission",
                        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                        "spawn": {"position": [-4, 0.45, 0]},
                        "bounds": {"min": [-30, -10, -30], "max": [30, 30, 30]},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [20, 1, 10],
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "air",
                                "kind": "red_coin",
                                "position": [-2, 2, 0],
                                "radius": 0.34,
                            },
                            {
                                "id": "far",
                                "kind": "red_coin",
                                "position": [3, 0.5, 0],
                                "radius": 0.34,
                            },
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [0, 0.5, 0],
                                "radius": 0.4,
                                "requires": {"red_coins": 2},
                                "spawn": {"trigger": "requirements", "at": "authored"},
                            },
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            state = plan(level, "main", output, cell=1, max_hops=20)
            self.assertTrue(state["success"])
            self.assertEqual(state["red_coins"], 2)
            recording = json.loads(output.read_text())
            self.assertEqual(recording["search_log"][0]["mission_collectible"], "air")
            with BatchEnv(level, variant="main", num_envs=2, seed=29) as env:
                for control in saved_controls(recording):
                    env.step(np.repeat(control[None, :], 2, axis=0))
                for index in range(2):
                    self.assertTrue(env.state(index)["success"])
                    self.assertEqual(env.state(index)["red_coins"], 2)

    def test_target_budget_prefers_a_clear_route_over_a_nearer_coin_behind_a_wall(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level = root / "detour.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "detour",
                        "name": "Costed coin approaches",
                        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                        "spawn": {"position": [-2, 0.45, 0]},
                        "bounds": {"min": [-15, -5, -15], "max": [15, 20, 15]},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [24, 1, 24],
                            },
                            {"id": "wall", "position": [0, 6, 0], "size": [1, 12, 16]},
                        ],
                        "collectibles": [
                            {"id": "near", "kind": "coin", "position": [2, 0.5, 0]},
                            {"id": "far", "kind": "coin", "position": [-9, 0.5, 0]},
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [2, 0.5, 0],
                                "requires": {"coins": 1},
                                "spawn": {"trigger": "requirements", "at": "player"},
                            },
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            recorded = {}
            for budget in (1, 2):
                output = root / f"budget-{budget}.json"
                state = plan(
                    level, "main", output, cell=1, max_hops=40, target_candidates=budget
                )
                self.assertTrue(state["success"])
                recorded[budget] = json.loads(output.read_text())
            self.assertEqual(
                recorded[1]["search_log"][0]["mission_collectible"], "near"
            )
            self.assertEqual(recorded[2]["search_log"][0]["mission_collectible"], "far")
            self.assertLess(recorded[2]["steps"], recorded[1]["steps"])
            with BatchEnv(level, variant="main", num_envs=8) as env:
                for control in saved_controls(recorded[2]):
                    env.step(np.repeat(control[None, :], 8, axis=0))
                for index in range(8):
                    state = env.state(index)
                    self.assertTrue(state["success"])
                    self.assertIn("far", state["collected"])
                    self.assertNotIn("near", state["collected"])
                    self.assertEqual(state["steps"], recorded[2]["steps"])

    def test_planner_waits_for_a_real_moving_gate_and_replays_every_wait_from_spawn(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "moving.json", root / "controls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "moving-route",
                        "name": "Moving obstruction",
                        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                        "spawn": {"position": [-5, 0.45, 0]},
                        "bounds": {"min": [-30, -10, -30], "max": [30, 40, 30]},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [20, 1, 4],
                            },
                            {
                                "id": "gate",
                                "position": [0, 4, 0],
                                "size": [1, 8, 8],
                                "motion": {
                                    "kind": "ping_pong",
                                    "axis": [0, 1, 0],
                                    "speed": 0.8,
                                    "amplitude": 10,
                                },
                            },
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [5, 0.45, 0],
                                "radius": 0.4,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            state = plan(level, "main", output, cell=1, max_hops=20)
            self.assertTrue(state["success"])
            recording = json.loads(output.read_text())
            self.assertEqual(recording["replans"][0]["reason"], "wait_for_geometry")
            self.assertGreaterEqual(recording["replans"][0]["steps"], 30)
            controls = saved_controls(recording)
            np.testing.assert_array_equal(controls[:30], np.zeros((30, 5)))
            with BatchEnv(level, variant="main", num_envs=2, seed=17) as env:
                for control in controls:
                    env.step(np.repeat(control[None, :], 2, axis=0))
                for index in range(2):
                    self.assertTrue(env.state(index)["success"])
                    self.assertEqual(env.state(index)["steps"], recording["steps"])

    def test_doomed_endpoints_are_rejected_and_finished_candidates_stop_early(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "fall.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "fall",
                        "name": "Survival window",
                        "spawn": {"position": [0, 0, 0]},
                        "bounds": {"min": [-2, -0.05, -2], "max": [2, 2, 2]},
                    }
                )
            )
            with BatchEnv(level) as source:
                search = HopSearch(level, "", modes=["single"])
                steps, calls = 0, 0
                native_step, native_state = search.env.step, search.env.state

                def advance(action):
                    nonlocal steps
                    steps += 1
                    return native_step(action)

                def state(index=0):
                    nonlocal calls
                    calls += 1
                    return native_state(index)

                search.env.step, search.env.state = advance, state
                try:
                    with source.snapshot() as saved:
                        result = search.choose(
                            saved,
                            [0, 0, 0],
                            horizon=60,
                            require_grounded=False,
                            minimum_survival=8,
                        )
                    self.assertIsNone(result)
                    self.assertLess(steps, 8)
                    self.assertLessEqual(calls, len(search.specs))
                    self.assertFalse(source.state()["terminated"])
                finally:
                    search.close()

    def test_wall_kicks_collect_a_goal_above_an_ordinary_jump(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "walls.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "wall-hop",
                        "name": "Wall kicks",
                        "physics_profile": "galaxy",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-30] * 3, "max": [30] * 3},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [30, 1, 30],
                            },
                            {
                                "id": "left",
                                "position": [-1.3, 5, 0],
                                "size": [1, 10, 6],
                            },
                            {
                                "id": "right",
                                "position": [1.3, 5, 0],
                                "size": [1, 10, 6],
                            },
                        ],
                        "collectibles": [
                            {
                                "id": "goal",
                                "kind": "star",
                                "position": [0, 8, 0],
                                "radius": 0.4,
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "goal"}],
                    }
                )
            )
            with BatchEnv(level, variant="main") as source:
                source.step(np.zeros((1, 5), np.float32))
                original = source.state()
                search = HopSearch(level, "main", modes=["wall", "spin_wall"])
                try:
                    with source.snapshot() as saved:
                        controls, info = search.choose(saved, [0, 8, 0], horizon=180)
                    self.assertEqual(source.state(), original)
                    self.assertTrue(info["success"])
                    self.assertGreater(np.count_nonzero(np.diff(controls[:, 2]) > 0), 1)
                    for action in controls:
                        source.step(action[None, :])
                    self.assertTrue(source.state()["success"])
                finally:
                    search.close()

    def test_air_spin_reaches_a_platform_above_an_ordinary_backflip(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "spin.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "spin-hop",
                        "name": "Native spin landing",
                        "physics_profile": "galaxy",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-30] * 3, "max": [30] * 3},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [30, 1, 30],
                            },
                            {"id": "high", "position": [3, 5, 0], "size": [4, 1, 4]},
                        ],
                    }
                )
            )
            with BatchEnv(level) as source:
                source.step(np.zeros((1, 5), np.float32))
                original = source.state()
                results = []
                for mode in ("backflip", "spin_backflip"):
                    search = HopSearch(level, "", modes=[mode])
                    try:
                        with source.snapshot() as saved:
                            results.append(
                                search.choose(saved, [3, 5.95, 0], horizon=150)
                            )
                    finally:
                        search.close()
                self.assertEqual(source.state(), original)
                self.assertGreater(results[0][1]["distance"], 1)
                controls, info = results[1]
                self.assertLess(info["distance"], 0.1)
                self.assertTrue((controls[:, 4] > 0.5).any())
                for action in controls:
                    source.step(action[None, :])
                self.assertTrue(source.state()["grounded"])
                self.assertGreater(source.state()["position"][1], 5.9)

    def test_triple_candidates_reach_native_third_jump_strength(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "runway.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "runway",
                        "name": "Running combo",
                        "physics_profile": "galaxy",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-100] * 3, "max": [100] * 3},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [100, 1, 100],
                            },
                            {
                                "id": "landing",
                                "position": [9, 3.5, 0],
                                "size": [6, 1, 6],
                            },
                        ],
                    }
                )
            )
            with BatchEnv(level) as source:
                for _ in range(4):
                    source.step(np.zeros((1, 5), np.float32))
                before = source.state()
                search = HopSearch(level, "")
                peak = np.zeros(len(search.specs))
                native_step = search.env.step

                def observe_jump(action):
                    result = native_step(action)
                    vertical = np.einsum(
                        "ij,ij->i", result[0][:, 3:6] * 20, result[0][:, 6:9]
                    )
                    np.maximum(peak, vertical, out=peak)
                    return result

                search.env.step = observe_jump
                try:
                    with source.snapshot() as snapshot:
                        search.choose(snapshot, [9, 4.45, 0], horizon=230)
                    # A side flip is below 14.1 m/s after the control frame;
                    # a real 16 m/s third jump remains above 14.5 m/s.
                    self.assertGreater(peak[search.mode == "triple"].max(), 14.5)
                    self.assertEqual(before, source.state())
                finally:
                    search.close()

    def test_airborne_frontier_is_explicit_and_does_not_complete_the_episode(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "air.json"
            level.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "air-frontier",
                        "name": "Air frontier",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-30] * 3, "max": [30] * 3},
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [20, 1, 20],
                            }
                        ],
                    }
                )
            )
            with BatchEnv(level) as source:
                source.step(np.zeros((1, 5), np.float32))
                search = HopSearch(level, "")
                try:
                    with source.snapshot() as snapshot:
                        controls, info = search.choose(
                            snapshot, [0, 2.2, 0], horizon=60, require_grounded=False
                        )
                    self.assertFalse(info["grounded_endpoint"])
                    self.assertFalse(info["success"])
                    for action in controls:
                        source.step(action[None, :])
                    self.assertFalse(source.state()["success"])
                    self.assertLess(source.observations[0, 12], 0.5)
                finally:
                    search.close()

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
