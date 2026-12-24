"""The DS throw response through the simulator's usual enemy contact and controls."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library, NativeError


def level():
    return {
        "schema_version": 1, "id": "ds_throw_test", "name": "DS throw fixture",
        "physics_profile": "mario64_ds", "player_physics": {"ds_motion": True},
        "spawn": {"position": [0, 0.45, 0.9], "yaw": 0},
        "bounds": {"min": [-40, -30, -60], "max": [40, 40, 60]}, "max_steps": 1_000,
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "platforms": [
            {"id": "deck", "shape": "box", "position": [0, -0.5, 1.4], "size": [4, 1, 1.2]},
            {"id": "floor", "shape": "box", "position": [0, -14.5, 0], "size": [50, 1, 100]},
        ],
        "enemies": [{"id": "thrower", "kind": "ds_thrower", "position": [0, 0, 0],
                     "radius": 0.82, "ds_throw": {"yaw": 0, "unit_scale": 0.01}}],
    }


def mobile_level(scene):
    document = level()
    document["platforms"] = [{"id": "arena", "shape": "box", "position": [0, -0.7, 0], "size": [100, 1, 100]}]
    document["enemies"][0]["position"] = [part / 409_600 for part in scene["home_fixed"]]
    document["enemies"][0]["ds_throw"]["mobile"] = True
    position = [part / 409_600 for part in scene["player_start_fixed"]]
    position[1] += 0.45
    document["spawn"]["position"] = position
    return document


def wake(env):
    """The recorded camera already showed him. Here he sleeps until the player comes near or his timer is seen to run."""
    actor = env.state()["ds_throwers"]["thrower"]
    state = [round(v * 409_600) for v in actor["position"]] + [actor["yaw"], actor["target"], actor["turn_rate"], 0]
    env.set_ds_thrower(*state, actor["timer"] + 1)
    env.set_ds_thrower(*state, actor["timer"])


@unittest.skipUnless(_find_library(None).is_file(), "needs a built native library")
class DsThrowTest(unittest.TestCase):
    def test_flight_landing_and_recovery_follow_the_recording(self):
        report = json.loads((ROOT / "benchmarks/ds_heave_ho_throw_20261204.json").read_text(encoding="utf-8"))
        self.assertTrue(report["second_run_identical"])
        samples = report["samples"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "throw.json"
            path.write_text(json.dumps(level()), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                env.step(np.zeros((1, 5), dtype=np.float32))
                initial = env.state()
                np.testing.assert_allclose(initial["velocity"], [0, 33.6, -12], atol=0.0002)
                self.assertFalse(initial["grounded"])
                initial = initial["position"]
                for control, expected in enumerate(samples[1:], 1):
                    # Holding the stick, jump and crouch must not interrupt the throw.
                    env.step(np.array([[1, 0, control % 2, 1 - control % 2, 0]], dtype=np.float32))
                    state = env.state()
                    with self.subTest(control=control):
                        # The game brushes a side wall. The fixture compares only rise and travel
                        # in the throw direction, with the same 14 m to the lower floor.
                        game = [(expected[axis] - samples[0][axis]) / 409_600 for axis in ("y", "z")]
                        native = [state["position"][index] - initial[index] for index in (1, 2)]
                        np.testing.assert_allclose(native, game, atol=0.0002, rtol=0)
                        self.assertEqual(state["health"], 8)
                env.step(np.array([[0, 1, 0, 0, 0]], dtype=np.float32))
                self.assertGreater(env.state()["position"][2], state["position"][2])

    def test_throw_sensor_requires_ds_movement(self):
        document = level()
        document["player_physics"]["ds_motion"] = False
        with TemporaryDirectory() as directory:
            path = Path(directory) / "throw.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(NativeError, "ds_thrower requires"):
                BatchEnv(path, num_envs=1)

    def test_mobile_thrower_matches_the_recorded_walk_chase_grab_and_pause(self):
        report = json.loads((ROOT / "benchmarks/ds_heave_ho_motion_20261204.json").read_text(encoding="utf-8"))
        self.assertTrue(report["second_run_identical"])
        idle = np.zeros((1, 5), np.float32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mobile.json"
            # Match the recorded heading and the state timer at entry. Other game actors
            # consume RNG too, so the whole episode's seed is not transferable.
            for name, seed, stop in (("pursuit", 3242, 140), ("outside_range", 2983, 25)):
                scene = report["scenes"][name]
                path.write_text(json.dumps(mobile_level(scene)), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=seed) as env:
                    wake(env)
                    launch = None
                    # The first two game samples precede the actor's first visible update.
                    for control, expected in enumerate(scene["samples"][2:stop], 1):
                        env.step(idle)
                        state = env.state()
                        actor = state["ds_throwers"]["thrower"]
                        with self.subTest(scene=name, control=control):
                            for field in ("phase", "turn_rate", "timer"):
                                self.assertEqual(actor[field], expected[field], field)
                            for field in ("yaw", "target"):
                                delta = (actor[field] - expected[field] + 32768) % 65536 - 32768
                                # Floating positions can cross one octant lookup entry a control early.
                                self.assertLessEqual(abs(delta), 10, field)
                            position = np.asarray(expected["position_fixed"]) / 409_600
                            np.testing.assert_allclose(actor["position"], position, atol=0.0001, rtol=0)
                        if launch is None and state["velocity"][1] > 25:
                            launch = control
                    if name == "pursuit":
                        self.assertEqual(launch, 50)
                        env.step(idle)
                        self.assertEqual(env.state()["ds_throwers"]["thrower"]["phase"], "wander")
                    else:
                        self.assertIsNone(launch)

    def test_mobile_thrower_stays_on_the_deck_and_restores_its_rng(self):
        report = json.loads((ROOT / "benchmarks/ds_heave_ho_motion_20261204.json").read_text(encoding="utf-8"))
        document = mobile_level(report["scenes"]["outside_range"])
        document["platforms"][0].update(position=[6, -0.7, 10], size=[5, 1, 0.8])
        document["platforms"].append({"id": "player_deck", "shape": "box",
                                      "position": [6, -0.7, 20.5], "size": [5, 1, 5]})
        idle = np.zeros((1, 5), np.float32)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edge.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=2983) as env:
                wake(env)
                initial_rng = env.state()["ds_rng_state"]
                with env.snapshot(0) as saved:
                    for _ in range(300):
                        env.step(idle)
                    state = env.state()
                    x, y, z = state["ds_throwers"]["thrower"]["position"]
                    self.assertTrue(3.5 <= x <= 8.5 and 9.6 <= z <= 10.4)
                    self.assertAlmostEqual(y, -0.2, places=5)
                    self.assertNotEqual(state["ds_rng_state"], initial_rng)
                    env.restore(saved)
                    for _ in range(300):
                        env.step(idle)
                    self.assertEqual(env.state(), state)

    def test_mobile_thrower_is_solid(self):
        report = json.loads((ROOT / "benchmarks/ds_heave_ho_motion_20261204.json").read_text(encoding="utf-8"))
        document = mobile_level(report["scenes"]["outside_range"])
        x, y, z = document["spawn"]["position"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "solid.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=2983) as env:
                # Facing away from him, so that he pushes before he can grab.
                centre = [x + 0.6, y - 0.45, z - 0.8]
                env.set_ds_thrower(*(part * 409_600 for part in centre), 0, 0, 0, 3, 70)
                env.step(np.zeros((1, 5), np.float32))
                away = np.asarray(env.state()["position"]) - [centre[0], y, centre[2]]
                self.assertAlmostEqual(np.hypot(away[0], away[2]), 1.22, places=3)
                self.assertAlmostEqual(away[0] / away[2], -0.75, places=3)
                env.set_ds_thrower(*(part * 409_600 for part in centre), 0, 0, 0, 3, 70)
                here = env.state()["position"]
                env.step(np.zeros((1, 5), np.float32))
                np.testing.assert_allclose(env.state()["position"], here, atol=0.001)

    def test_mobile_thrower_stops_at_a_wall_in_front(self):
        report = json.loads((ROOT / "benchmarks/ds_heave_ho_motion_20261204.json").read_text(encoding="utf-8"))
        document = mobile_level(report["scenes"]["outside_range"])
        document["platforms"].append({"id": "wall", "shape": "box", "position": [6, 0.8, 10.7], "size": [6, 2, 0.1]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wall.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=2983) as env:
                for _ in range(8):
                    env.step(np.zeros((1, 5), np.float32))
                self.assertAlmostEqual(env.state()["ds_throwers"]["thrower"]["position"][2], 10.0)
