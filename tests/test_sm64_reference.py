"""Optional movement reference: ABI/geometry tests plus local-ROM integration."""
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.reference import (ACT_GROUND_POUND, ACT_GROUND_POUND_LAND, SM64Reference, SM64ReferenceEnv,
                                _Surface, _Inputs, _State, _Geometry, _surfaces)


EVENT_LEVEL = {
    "schema_version": 1, "id": "events", "name": "Dynamic events", "physics_profile": "mario64",
    "spawn": {"position": [0, .55, 0], "yaw": 0},
    "bounds": {"min": [-20, -10, -20], "max": [20, 20, 20]},
    "platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [40, 1, 40]}],
    "switches": [{"id": "sw", "kind": "ground_pound", "position": [0, .4, 0], "radius": .45}],
    "breakables": [{"id": "box", "kind": "box", "position": [5, .3, 0], "size": [.8, .6, .8]}],
    "collectibles": [
        {"id": "blue", "kind": "coin", "position": [8, .55, 0], "value": 5, "radius": .45,
         "spawn": {"trigger": "switch", "source": "sw", "at": "authored", "lifetime_steps": 4}},
        {"id": "loot", "kind": "coin", "position": [0, .55, 0], "value": 3, "radius": .45,
         "spawn": {"trigger": "breakable", "source": "box", "at": "source"}},
        {"id": "star", "kind": "star", "position": [30, 0, 0], "requires": {"coins": 3},
         "spawn": {"trigger": "requirements", "at": "player"}},
    ],
    "max_steps": 500,
}


class _FakeNative:
    """Minimal stand-in so the event rules can be tested without the ROM/DLL."""
    def __init__(self, level):
        self.level, self.variant, self.variant_data = level, "", {}
        self.steps, self.spawn_waypoint = 0, None
        self.bounds = np.asarray([[-20, -10, -20], [20, 20, 20]], dtype=np.float64)
        self.next = {"position": [0, 0, 0], "velocity": [0, 0, 0], "face_angle": 0.0,
                     "health_raw": 0x880, "health": 8, "action": 0}

    def reset(self):
        self.steps = 0
        return dict(self.next)

    def tick(self, action):
        self.steps += 1
        return dict(self.next)

    def close(self):
        pass


def _fake_env(level=EVENT_LEVEL):
    env = SM64ReferenceEnv.__new__(SM64ReferenceEnv)
    env.native = _FakeNative(level)
    env._collectibles, env._waypoints = list(level["collectibles"]), []
    env._ordered_waypoints = []
    env._switches, env._breakables = list(level["switches"]), list(level["breakables"])
    env.reset()
    return env


class DynamicEventRuleTests(unittest.TestCase):
    """Same contract as the Rust core (tests/simulation.rs), without ROM/DLL."""

    def act(self, env, position, action):
        env.native.next.update(position=position, action=action)
        return env.step([0, 0, 0, 0, 0])

    def test_switch_needs_landing_and_blue_coin_expires(self):
        env = _fake_env()
        self.assertEqual(env.spawned, set())
        self.act(env, [0, 0, 0], ACT_GROUND_POUND)  # diving through is not enough
        self.assertEqual(env.activated_switches, set())
        self.act(env, [0, 0, 0], ACT_GROUND_POUND_LAND)
        self.assertEqual(env.activated_switches, {"sw"})
        self.assertIn("blue", env.spawned)
        self.assertEqual(list(env.collectible_positions["blue"]), [8, .55, 0])
        for _ in range(4):
            self.act(env, [-10, 0, 0], 0)
        self.assertIn("blue", env.expired)
        self.assertNotIn("blue", env.spawned)
        self.act(env, [0, 0, 0], ACT_GROUND_POUND_LAND)
        self.assertNotIn("blue", env.spawned, "switch fires once")
        env.reset()
        self.assertEqual((env.activated_switches, env.expired, env.spawned), (set(), set(), set()))

    def test_breakable_loot_spawns_at_source_once_and_unlocks_the_star(self):
        env = _fake_env()
        self.act(env, [5, 0, 0], 0)  # touching the box is not an attack
        self.assertEqual(env.broken_breakables, set())
        _, reward, *_ = self.act(env, [5, 0, 0], ACT_GROUND_POUND)
        self.assertEqual(env.broken_breakables, {"box"})
        self.assertIn("loot", env.collected)  # Mario is on top of the source position
        self.assertEqual(env.coins, 3)
        self.assertGreater(reward, .09)
        # The 100-coin style star appears where the requirement is met and ends the run.
        self.assertIn("star", env.collected)
        self.assertTrue(env.success)
        self.assertEqual(list(env.collectible_positions["star"]), [5, .8, 0])
        snapshot = env._last_state
        self.assertEqual(snapshot["broken_breakables"], ["box"])
        self.assertIn("star", snapshot["spawned_collectibles"])

    def test_dormant_items_are_not_collectable(self):
        env = _fake_env()
        self.act(env, [8, 0, 0], 0)
        self.assertEqual(env.coins, 0)
        self.assertEqual(env.collected, set())

    def test_spawn_offset_requires_a_separate_pickup_and_stays_at_the_trigger(self):
        level = json.loads(json.dumps(EVENT_LEVEL))
        level["collectibles"][-1]["spawn"]["offset"] = [0, 3, 0]
        env = _fake_env(level)
        self.act(env, [5, 0, 0], ACT_GROUND_POUND)
        self.assertEqual(env.coins, 3)
        self.assertFalse(env.success)
        self.assertNotIn("star", env.collected)
        np.testing.assert_allclose(env.collectible_positions["star"], [5, 3.8, 0])
        self.act(env, [7, 0, 0], 0)
        np.testing.assert_allclose(env.collectible_positions["star"], [5, 3.8, 0])
        self.act(env, [5, 3, 0], 0)
        self.assertIn("star", env.collected)
        self.assertTrue(env.success)


class ReferenceContractTests(unittest.TestCase):
    def test_c_abi_layout_has_expected_native_padding(self):
        self.assertEqual(ct.sizeof(_Surface), 44)
        self.assertEqual(ct.sizeof(_Inputs), 20)
        self.assertEqual(ct.sizeof(_State), 60)
        self.assertEqual(ct.sizeof(_Geometry), 40 if ct.sizeof(ct.c_void_p) == 8 else 20)
        self.assertEqual(_State.action.offset, 36)

    def test_box_top_is_wound_as_an_original_sm64_floor(self):
        value = {"platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [10, 1, 10]}]}
        surfaces = _surfaces(value, "", Path("absent"))
        top_normals = []
        for surface in surfaces:
            vertices = np.array([[surface.vertices[i][j] for j in range(3)] for i in range(3)])
            if (vertices[:, 1] == 0).all():
                top_normals.append(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
        self.assertEqual(len(top_normals), 2)
        self.assertTrue(all(normal[1] > 0 for normal in top_normals))

    def test_moving_geometry_and_invalid_triangles_fail_explicitly(self):
        moving = {"platforms": [{"position": [0, 0, 0], "size": [1, 1, 1], "motion": {"kind": "rotate"}}]}
        with self.assertRaises(ValueError):
            _surfaces(moving, "", Path("absent"))
        invalid = {"meshes": [{"vertices": [[0, 0, 0]], "triangles": [[0, 1, 2]]}]}
        with self.assertRaises(ValueError):
            _surfaces(invalid, "", Path("absent"))

    def test_galaxy_profile_rejected_before_any_native_initialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "galaxy.json"
            path.write_text(json.dumps({"physics_profile": "galaxy"}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Galaxy"):
                SM64Reference(path, "unused.nds")


ROM = Path(os.environ.get("MARIO_RL_SM64_ROM", ROOT / "roms/baserom.us.z64"))
LIBRARY = Path(os.environ.get("LIBSM64_LIBRARY", ROOT / "local_assets/libsm64/dist/libsm64.dll"))
if sys.platform != "win32":
    LIBRARY = LIBRARY.with_name("libsm64.dylib" if sys.platform == "darwin" else "libsm64.so")


@unittest.skipUnless(ROM.is_file() and LIBRARY.is_file(), "optional local US ROM/libsm64 build are not present")
class ActualMovementTests(unittest.TestCase):
    def test_original_controller_idle_short_jump_and_landing_on_genuine_ttc(self):
        with SM64Reference(ROOT / "levels/ttc_sm64_static.json", ROM) as world:
            for _ in range(120):
                world.tick([0, 0, 0, 0, 0])
            idle = world.state()
            self.assertAlmostEqual(idle["position"][1], -48.22, places=3)
            trajectory = [world.tick([0, 0, 1, 0, 0])]
            trajectory.extend(world.tick([0, 0, 0, 0, 0]) for _ in range(119))
            rise = max(row["position"][1] for row in trajectory) - idle["position"][1]
            self.assertGreater(rise, .5)
            self.assertLess(rise, 2)
            self.assertAlmostEqual(trajectory[-1]["position"][1], idle["position"][1], places=3)
            self.assertEqual(trajectory[-1]["health"], 8)
            self.assertTrue(all(np.isfinite(row["position"] + row["velocity"]).all() for row in trajectory))

    def test_original_ttc_dynamic_geometry_runs_idle(self):
        with SM64Reference(ROOT / "levels/tick_tock_clock_original.json", ROM, "star_01_slow") as world:
            self.assertEqual(world.state()["dynamic_objects"], 58)
            initial = world.motion_poses()
            trajectory = [world.tick([0, 0, 0, 0, 0]) for _ in range(120)]
            final = world.motion_poses()
            self.assertTrue(any(not np.allclose(initial[key][0], final[key][0])
                                or not np.allclose(initial[key][1], final[key][1]) for key in initial))
            self.assertEqual(trajectory[-1]["health"], 8)
            self.assertTrue(all(np.isfinite(row["position"] + row["velocity"]).all() for row in trajectory))
            before = world.motion_poses()
            world.respawn(world.spawn)
            self.assertEqual(world.steps, 120)
            for key, (position, rotation) in world.motion_poses().items():
                np.testing.assert_array_equal(position, before[key][0])
                np.testing.assert_array_equal(rotation, before[key][1])

    def test_the_ported_mario_follows_the_original_through_a_minute_of_controls(self):
        def box(name, position, half, climb=0.0):
            corners = [[half[axis] if index >> axis & 1 else -half[axis] for axis in range(3)] for index in range(8)]
            corners = [[x, y + climb * (x + half[0]), z] for x, y, z in corners]
            sides = [[2, 6, 7], [2, 7, 3], [0, 1, 5], [0, 5, 4], [4, 5, 7], [4, 7, 6],
                     [0, 2, 3], [0, 3, 1], [1, 3, 7], [1, 7, 5], [0, 4, 6], [0, 6, 2]]
            return {"id": name, "position": position, "vertices": corners, "triangles": sides,
                    "surfaces": ["SURFACE_DEFAULT"] * 12}

        level = {
            "schema_version": 1, "id": "n64", "name": "n64", "physics_profile": "mario64",
            "spawn": {"position": [0, .45, 0], "yaw": 0}, "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
            "bounds": {"min": [-75, -20, -75], "max": [75, 80, 75]}, "max_steps": 10**6,
            "meshes": [box("ground", [0, -1, 0], [70, 1, 70]), box("step", [6, .5, 3], [2, .5, 9]),
                       box("ledge", [-6, 1.5, 0], [2, 1.5, 12]), box("wall", [0, 6, 9], [14, 6, 1]),
                       box("roof", [0, 4, -9], [4, .5, 4]), box("slope", [18, -.45, -4], [9, .5, 7], .5)],
            "player_physics": {"n64_body": True, "n64_like_libsm64": True},
        }
        random = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with SM64Reference(path, ROM) as world:
                neutral = np.zeros((1, 5), np.float32)
                for _ in range(120):
                    start = world.tick(neutral[0])
                # libsm64 rounds the start; the simulator begins where it stood still.
                level["spawn"]["position"] = (np.array(start["position"]) + [0, .45, 0]).tolist()
                path.write_text(json.dumps(level), encoding="utf-8")
                env = BatchEnv(path)
                self.addCleanup(env.close)
                for _ in range(120):
                    env.step(neutral)
                stick, held, worst = np.zeros(2), np.zeros(3, int), 0.0
                for _ in range(1800):
                    if random.random() < .08:
                        angle = random.uniform(0, 2 * np.pi)
                        stick = random.choice([1, 1, 1, .6, 0]) * np.array([np.cos(angle), np.sin(angle)])
                    held = np.where(held > 0, held - 1, np.where(random.random(3) < [.08, .02, .03], random.integers(1, 12, 3), 0))
                    control = np.array([*stick, *(held > 0)], np.float32)
                    # libsm64's course is seen in a mirror.
                    truth = world.tick(control * np.array([-1, -1, 1, 1, 1], np.float32))
                    env.step(control[None])
                    if env.terminated[0]:
                        break
                    here = np.array(env.state()["position"]) - [0, .45, 0]
                    worst = max(worst, np.abs(here - truth["position"]).max())
                self.assertLess(worst, .002)
                self.assertGreater(np.linalg.norm(np.subtract(truth["position"], start["position"])), 1)

    def test_ping_pong_box_transports_idle_mario(self):
        level = {
            "physics_profile": "mario64",
            "spawn": {"position": [0, .55, 0], "yaw": 0},
            "bounds": {"min": [-10, -10, -10], "max": [10, 10, 10]},
            "platforms": [{
                "id": "carrier",
                "position": [0, -.5, 0],
                "size": [6, 1, 6],
                "motion": {"kind": "ping_pong", "axis": [1, 0, 0], "amplitude": 1, "speed": 1},
            }],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "moving_box.json"
            path.write_text(json.dumps(level), encoding="utf8")
            with SM64Reference(path, ROM) as world:
                self.assertEqual(world.state()["dynamic_objects"], 1)
                trajectory = [world.state()]
                trajectory.extend(world.tick([0, 0, 0, 0, 0]) for _ in range(120))

        positions = np.asarray([row["position"] for row in trajectory])
        box_x = np.sin([row["time"] for row in trajectory])
        # Native positions are quantized to centimeters; allow additional contact slack.
        self.assertLess(np.abs(positions[:, 0] - box_x).max(), .05)
        self.assertGreater(np.ptp(positions[:, 0]), 1.5)
        self.assertEqual(trajectory[-1]["health"], 8)

    def test_waypoint_spawn_reward_and_respawn(self):
        level = {
            "schema_version": 1, "id": "waypoints", "name": "Waypoints",
            "physics_profile": "mario64", "spawn": {"position": [0, .55, 0], "yaw": 0},
            "bounds": {"min": [-10, -10, -10], "max": [10, 10, 10]},
            "default_variant": "main",
            "variants": [
                {"id": "main", "goal_star": "goal"},
                {"id": "segment", "spawn_waypoint": "route_2", "goal_star": "goal"},
            ],
            "platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [30, 1, 30]}],
            "waypoints": [
                {"id": "route_1", "position": [0, .8, 0], "radius": .5, "reward": 1, "ordered": True, "respawn": True},
                {"id": "route_2", "position": [4, .55, 0], "radius": .5, "reward": 2, "ordered": True, "spawn": True, "respawn": True},
                {"id": "route_3", "position": [6, .55, 0], "radius": .5, "reward": 3, "ordered": True},
            ],
            "collectibles": [{"id": "goal", "kind": "star", "position": [8, .55, 0], "requires": {"waypoints": 3}}],
            "max_steps": 100,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "waypoints.json"
            path.write_text(json.dumps(level), encoding="utf8")
            with SM64ReferenceEnv(path, ROM, "segment") as env:
                state = env._info(env.native.state())["state"]
                self.assertEqual(state["waypoints"], ["route_1", "route_2"])
                self.assertEqual(state["next_waypoint"], "route_3")
                self.assertEqual(state["respawn_waypoint"], "route_2")
                self.assertEqual(state["deaths"], 0)
            with SM64ReferenceEnv(path, ROM, "main") as env:
                _, reward, terminated, truncated, info = env.step([0, 0, 0, 0, 0])
                self.assertAlmostEqual(reward, .999)
                self.assertEqual(info["state"]["waypoints"], ["route_1"])
                self.assertFalse(terminated or truncated)
                _, reward, _, _, _ = env.step([0, 0, 0, 0, 0])
                self.assertAlmostEqual(reward, -.001)
                env.native.bounds = np.asarray([[-10, -10, -10], [-1, 10, 10]], dtype=np.float64)
                _, reward, terminated, truncated, info = env.step([0, 0, 0, 0, 0])
                self.assertAlmostEqual(reward, -5.001)
                self.assertFalse(terminated or truncated)
                self.assertEqual(info["state"]["deaths"], 1)
                self.assertEqual(info["state"]["steps"], 3)
                self.assertEqual(info["state"]["health"], 8)
                self.assertEqual(info["state"]["respawn_waypoint"], "route_1")

    def test_single_world_lifetime_lock_and_reset(self):
        with SM64Reference(ROOT / "levels/ttc_sm64_static.json", ROM) as world:
            with self.assertRaisesRegex(RuntimeError, "one reference world"):
                SM64Reference(ROOT / "levels/ttc_sm64_static.json", ROM)
            for action in [[0, 0, 0, 0, 0], [0, 0, 1, 0, 0]]:
                world.tick(action)
            a = world.reset()
            b = world.reset()
            self.assertEqual(a["position"], b["position"])
            self.assertEqual(a["action"], b["action"])
        with SM64Reference(ROOT / "levels/ttc_sm64_static.json", ROM) as next_world:
            self.assertEqual(next_world.state()["health"], 8)


if __name__ == "__main__":
    unittest.main()
