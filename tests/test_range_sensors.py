"""Body-frame geometry sensors, read-only native buffers and learner integration."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples")]
from mario_rl import BatchEnv, MarioEnv
from mario_rl.env import NativeError
from mario_rl.rl_task import RLTask, TaskConfig, native_vector_observation
from mario_rl.sensors import body_rays
from mario_rl.wrappers import RaycastFeatures

TORCH = importlib.util.find_spec("torch") is not None
try:
    with BatchEnv(ROOT / "levels/tutorial.json") as probe:
        READY = hasattr(probe._lib, "mrl_raycast")
except (FileNotFoundError, NativeError):
    READY = False

FLAT = {
    "schema_version": 1,
    "id": "rays",
    "name": "Ray sensor task",
    "spawn": {"position": [0, 0.45, 0]},
    "bounds": {"min": [-20, -20, -20], "max": [20, 20, 20]},
    "max_steps": 100,
    "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [30, 1, 30]}],
    "collectibles": [
        {"id": "goal", "kind": "star", "position": [8, 0.45, 0], "radius": 0.5}
    ],
    "variants": [{"id": "main", "goal_star": "goal"}],
    "default_variant": "main",
}


class BodyRayFrames(unittest.TestCase):
    def test_local_axes_follow_gravity_and_handle_parallel_facing(self):
        obs = np.zeros((2, 64), np.float32)
        obs[:, :3] = [1, 2, 3]
        obs[0, 6:9] = [0, 1, 0]
        obs[1, 6:9] = [1, 0, 0]
        obs[:, 9:12] = [0, 0, 1]
        rays = body_rays(obs, np.eye(3))
        np.testing.assert_allclose(
            rays[:, :, 0:3], np.broadcast_to([50, 100, 150], (2, 3, 3))
        )
        np.testing.assert_allclose(rays[0, :, 3:], np.eye(3))
        np.testing.assert_allclose(rays[1, :, 3:], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        obs[1, 9:12] = [1, 0, 0]
        fallback = body_rays(obs, np.eye(3))[1, :, 3:]
        np.testing.assert_allclose(fallback @ fallback.T, np.eye(3))
        for bad in [np.zeros((1, 3)), np.ones((1025, 3)), [[np.nan, 0, 1]]]:
            with self.assertRaises(ValueError):
                body_rays(obs, bad)


@unittest.skipUnless(READY, "needs native raycast ABI")
class RangeSensors(unittest.TestCase):
    def test_native_queries_reuse_outputs_without_mutating_state_or_aliasing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(FLAT))
            with BatchEnv(path, num_envs=2) as env:
                before = [env.state(i) for i in range(2)]
                obs = env.observations.copy()
                rays = body_rays(obs, [[0, -100, 0], [0, 1, 0]])
                output = np.empty((2, 2), np.float32)
                self.assertIs(env.raycast(rays, out=output), output)
                np.testing.assert_allclose(output, [[0.45, 20], [0.45, 20]], atol=1e-6)
                self.assertEqual([env.state(i) for i in range(2)], before)
                np.testing.assert_array_equal(env.observations, obs)
                with self.assertRaises(ValueError):
                    env.raycast(rays, out=rays.reshape(-1)[:4].reshape(2, 2))
                with self.assertRaises(ValueError):
                    env.raycast(rays, out=output.astype(np.float64))
                output.setflags(write=False)
                with self.assertRaises(ValueError):
                    env.raycast(rays, out=output)
                for limit in [0, -1, np.nan, np.inf, 10001]:
                    with self.assertRaises(ValueError):
                        env.raycast(rays, max_distance=limit)
                with self.assertRaises(NativeError):
                    env.raycast(np.zeros((2, 1, 6), np.float32))

    def test_wrapper_and_actual_truncated_successor_share_the_120_value_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(FLAT))
            with RaycastFeatures(MarioEnv(path), max_distance=8) as env:
                observation, _ = env.reset(seed=0)
                self.assertEqual(observation.shape, (76,))
                self.assertTrue(env.observation_space.contains(observation))
            path.write_text(json.dumps({**FLAT, "max_steps": 1}))
            with RLTask(
                path,
                Path(folder) / "task",
                TaskConfig(
                    observation="lidar",
                    num_envs=2,
                    start_fraction=1,
                    segment=1,
                    sensor_range=8,
                ),
            ) as task:
                self.assertEqual(task.observation.shape, (2, 120))
                _, _, successor, _, truncated, _ = task.step(
                    np.zeros(2, dtype=np.int64)
                )
                self.assertTrue(truncated.all())
                with BatchEnv(task.level, num_envs=2) as reference:
                    reference.step(np.zeros((2, 5), np.float32))
                    expected = native_vector_observation(
                        reference, "lidar", sensor_range=8
                    )
                np.testing.assert_allclose(successor, expected)

    @unittest.skipUnless(TORCH, "needs optional PyTorch")
    def test_both_learners_train_reload_and_evaluate_lidar_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(FLAT))
            for algorithm in ["ppo", "btr"]:
                directory = Path(folder) / algorithm
                command = [
                    sys.executable,
                    str(ROOT / "examples/train_learner_comparison.py"),
                    "--algorithm",
                    algorithm,
                    "--level",
                    str(path),
                    "--variant",
                    "main",
                    "--run-dir",
                    str(directory),
                    "--obs",
                    "lidar",
                    "--sensor-range",
                    "8",
                    "--transitions",
                    "64",
                    "--num-envs",
                    "2",
                    "--device",
                    "cpu",
                    "--torch-threads",
                    "1",
                    "--hidden",
                    "32",
                    "--batch-size",
                    "8",
                    "--ppo-rollout",
                    "8",
                    "--learning-starts",
                    "8",
                    "--quantiles",
                    "2",
                    "--replay-ratio",
                    "0.25",
                    "--eval-episodes",
                    "2",
                    "--eval-cap",
                    "20",
                ]
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=120
                )
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
                summary = json.loads((directory / "training_summary.json").read_text())
                self.assertGreater(summary["optimizer_updates"], 0)
                manifest = json.loads((directory / "manifest.json").read_text())
                self.assertEqual(manifest["task_signature"]["observation_shape"], [120])
                self.assertEqual(summary["evaluation"]["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
