"""Native motion/gravity sampling and optional original-controller TTC clock."""

import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.kinematics import NativeKinematics, TtcMotionClock

try:
    READY = hasattr(ct.CDLL(str(_find_library(None))), "mrl_motion_poses")
except (FileNotFoundError, OSError):
    READY = False


@unittest.skipUnless(READY, "needs a rebuilt native library with kinematics sampling")
class Kinematics(unittest.TestCase):
    def fixture(self, folder):
        mesh = {
            "id": "wheel",
            "vertices": [[-1, 0, -1], [1, 0, -1], [0, 0, 1]],
            "triangles": [[0, 2, 1]],
            "position": [0, 5, 0],
            "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 1.5},
        }
        document = {
            "schema_version": 1,
            "id": "sampling",
            "name": "Sampling",
            "spawn": {"position": [20, 0.45, 0]},
            "bounds": {"min": [-100] * 3, "max": [100] * 3},
            "platforms": [
                {"id": "ground", "position": [20, -0.5, 0], "size": [10, 1, 10]}
            ],
            "gravity": {"mode": "uniform", "vector": [0, -10, 0]},
            "gravity_fields": [
                {
                    "id": "planet",
                    "kind": "point",
                    "center": [0, 0, 0],
                    "radius": 5,
                    "strength": 20,
                    "distance_mode": "constant",
                    "priority": 1,
                }
            ],
            "meshes": [mesh],
        }
        path = Path(folder) / "sampling.json"
        path.write_text(json.dumps(document), encoding="utf8")
        return path

    def test_native_arrays_match_debug_poses_and_restore_the_same_clock(self):
        with tempfile.TemporaryDirectory() as folder, BatchEnv(
            self.fixture(folder), num_envs=2
        ) as env:
            sampling = NativeKinematics(env)
            self.assertEqual(sampling.indices.tolist(), [0])
            before = sampling.motion_poses().copy()
            with env.snapshot() as snapshot:
                for _ in range(30):
                    env.step(np.zeros((2, 5), np.float32))
                poses = sampling.motion_poses()
                self.assertFalse(np.allclose(before, poses))
                for i in range(2):
                    pose = env.state(i)["mesh_poses"]["wheel"]
                    np.testing.assert_allclose(
                        poses[i, 0], pose["position"] + pose["rotation"], atol=2e-6
                    )
                env.restore(snapshot)
                np.testing.assert_array_equal(before, sampling.motion_poses())

    def test_gravity_uses_the_current_field_state_and_validates_aliases_and_counts(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder, BatchEnv(
            self.fixture(folder)
        ) as env:
            sampling = NativeKinematics(env)
            points = np.array([[2, 0, 0], [-2, 0, 0], [20, 0, 0]], np.float32)
            np.testing.assert_allclose(
                sampling.gravity(points),
                [[-20, 0, 0], [20, 0, 0], [0, -10, 0]],
                atol=1e-5,
            )
            with self.assertRaises(ValueError):
                sampling.gravity(points, out=points)
            with self.assertRaises(ValueError):
                sampling.gravity([[float("nan"), 0, 0]])
            with self.assertRaises(IndexError):
                sampling.gravity(points, index=1)
            empty = sampling.gravity(np.empty((0, 3), np.float32))
            self.assertEqual(empty.shape, (0, 3))
            output = np.full((1, 1, 7), 123, np.float32)
            self.assertEqual(env._lib.mrl_motion_poses(env._handle, output, 1), -1)
            self.assertTrue((output == 123).all())
            unaligned = np.ndarray(
                (1, 1, 7), dtype=np.float32, buffer=bytearray(29), offset=1
            )
            with self.assertRaises(ValueError):
                sampling.motion_poses(unaligned)
            unaligned_points = np.ndarray(
                (1, 3), dtype=np.float32, buffer=bytearray(13), offset=1
            )
            unaligned_points[:] = [20, 0, 0]
            np.testing.assert_allclose(
                sampling.gravity(unaligned_points), [[0, -10, 0]]
            )

    def test_ttc_proxy_uses_the_same_source_frames_as_a_native_world(self):
        from retail_guard import require_local_asset

        path = ROOT / "levels/tick_tock_clock_original.json"
        require_local_asset(path)
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        variant = "star_01_random"
        items = [
            m
            for m in document["meshes"]
            if m.get("motion", {}).get("ttc")
            and (not m.get("variants") or variant in m["variants"])
        ]
        clock = TtcMotionClock(items)
        try:
            with BatchEnv(path, variant=variant) as env:
                sample = NativeKinematics(env)
                for _ in range(90):
                    env.step(np.zeros((1, 5), np.float32))
                    clock.step()
                expected = sample.motion_poses()[0]
                actual = clock.sampler.motion_poses()[0]
                np.testing.assert_array_equal(actual, expected)
                clock.reset()
                env.reset()
                np.testing.assert_array_equal(
                    clock.sampler.motion_poses()[0], sample.motion_poses()[0]
                )
        finally:
            clock.close()


if __name__ == "__main__":
    unittest.main()
