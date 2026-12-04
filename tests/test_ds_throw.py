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
