"""Own-command observation, reset/restore boundaries and frozen-policy parity."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples")]
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.rl_task import RLTask, TaskConfig, native_vector_observation

try:
    READY = _find_library(None).is_file()
except FileNotFoundError:
    READY = False
TORCH = importlib.util.find_spec("torch") is not None


def level(path, cap=120):
    data = {"schema_version": 1, "id": "history", "name": "History contract",
            "spawn": {"position": [0, .45, 0]},
            "bounds": {"min": [-30, -10, -30], "max": [30, 30, 30]},
            "default_variant": "v", "variants": [{"id": "v", "goal_star": "star", "max_steps": cap}],
            "platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [40, 1, 40]}],
            "collectibles": [{"id": "star", "kind": "star", "position": [0, .5, 5]}]}
    path.write_text(json.dumps(data), encoding="utf-8")


@unittest.skipUnless(READY, "needs the native library")
class ActionHistoryTests(unittest.TestCase):
    def test_disabled_identity_and_zero_ablation_preserve_native_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source.json"; level(source)
            with RLTask(source, root / "none", TaskConfig(num_envs=2, start_fraction=1)) as plain, RLTask(
                    source, root / "zero", TaskConfig(num_envs=2, start_fraction=1, action_history="zero")) as zero:
                self.assertNotIn("action_history", plain.signature["task"])
                self.assertEqual(plain.observation.shape, (2, 64))
                self.assertEqual(zero.observation.shape, (2, 69))
                self.assertEqual(plain.level_hash, zero.level_hash)
                for labels in (np.array([1, 7]), np.array([9, 18])):
                    plain.step(labels); zero.step(labels)
                    np.testing.assert_array_equal(plain.observation, zero.observation[:, :64])
                    np.testing.assert_array_equal(zero.observation[:, -5:], 0)
                with self.assertRaises(ValueError):
                    native_vector_observation(plain.env, "vector", last_controls=np.zeros((2, 6)))
                with self.assertRaises(ValueError):
                    native_vector_observation(plain.env, "vector", last_controls=np.full((2, 5), np.nan))
            with self.assertRaises(ValueError):
                RLTask(source, root / "pixels", TaskConfig(observation="pixels", action_history="requested"))
            with RLTask(source, root / "extended", TaskConfig(num_envs=2, action_preset="sunshine33", action_history="requested")) as task:
                self.assertEqual(task.observation.shape, (2, 72))

    def test_requested_history_excludes_action_corruption_and_resets_after_successor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source.json"; level(source, cap=1)
            with RLTask(source, root / "task", TaskConfig(num_envs=16, start_fraction=1, action_history="requested", action_noise=1)) as task:
                commands = []; original = task.env.step
                def capture(actions):
                    commands.append(actions.copy())
                    return original(actions)
                labels = np.ones(16, dtype=int)
                with patch.object(task.env, "step", capture):
                    state, _, successor, _, truncated, _ = task.step(labels)
                np.testing.assert_array_equal(state[:, -5:], 0)
                np.testing.assert_array_equal(successor[:, -5:], task.table[labels])
                self.assertFalse(np.array_equal(commands[0], task.table[labels]))
                self.assertTrue(truncated.all())
                np.testing.assert_array_equal(task.observation[:, -5:], 0)

    def test_self_discovered_archive_restores_its_own_requested_control(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source.json"; level(source, cap=2)
            with RLTask(source, root / "task", TaskConfig(num_envs=1, start_fraction=0, archive_interval=100, action_history="requested")) as task:
                task.step(np.array([1])); before = task.observation.copy()
                position = task.env.observations[0, :3] * 50
                task._offer(0, position, float(np.linalg.norm(position - task.goal)))
                _, _, successor, _, truncated, _ = task.step(np.array([7]))
                self.assertTrue(truncated[0] and task.from_archive[0])
                np.testing.assert_array_equal(successor[0, -5:], task.table[7])
                np.testing.assert_array_equal(task.observation, before)

    @unittest.skipUnless(TORCH, "needs optional PyTorch")
    def test_frozen_evaluation_loads_history_and_observes_requests_before_noise(self):
        import train_learner_comparison as trainer
        from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
        from mario_rl.value_learning import ValueAgent, ValueConfig
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source.json"; level(source)
            for mode in ("zero", "requested"):
                with RLTask(source, root / mode, TaskConfig(num_envs=2, start_fraction=1, action_history=mode)) as task:
                    for algorithm in ("ppo", "btr"):
                        agent = (PolicyAgent((69,), len(task.table), PolicyConfig(hidden=8)) if algorithm == "ppo"
                                 else ValueAgent((69,), len(task.table), ValueConfig(hidden=8, quantiles=2)))
                        checkpoint = task.directory / f"{algorithm}.pt"
                        trainer.checkpoint(checkpoint, algorithm, agent, task, {})
                        seen = []
                        def choose(agent, observation, deterministic=False):
                            seen.append(observation.copy())
                            return np.ones(len(observation), dtype=np.int64)
                        with patch.object(type(agent), "act", choose):
                            result = trainer.evaluate(checkpoint, episodes=2, cap=4, seed=1, action_noise=1)
                        self.assertEqual(result["action_history"], mode)
                        self.assertEqual(result["random_action_draws"], 8)
                        np.testing.assert_array_equal(seen[0][:, -5:], 0)
                        for observation in seen[1:]:
                            expected = task.table[np.ones(2, dtype=int)] if mode == "requested" else np.zeros((2, 5))
                            np.testing.assert_array_equal(observation[:, -5:], expected)

    @unittest.skipUnless(TORCH, "needs optional PyTorch")
    def test_actual_ppo_and_btr_updates_accept_history_successors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source.json"; level(source)
            for algorithm in ("ppo", "btr"):
                run = root / algorithm
                args = [sys.executable, str(ROOT / "examples/train_learner_comparison.py"),
                        "--algorithm", algorithm, "--level", str(source), "--variant", "v",
                        "--run-dir", str(run), "--action-history", "requested", "--start-fraction", "1",
                        "--num-envs", "2", "--transitions", "16", "--hidden", "8", "--batch-size", "4",
                        "--ppo-rollout", "4", "--learning-starts", "4", "--n-step", "1", "--quantiles", "2",
                        "--replay-size", "32", "--replay-ratio", "1", "--eval-episodes", "0", "--device", "cpu"]
                completed = subprocess.run(args, capture_output=True, text=True, timeout=120,
                                           env={**os.environ, "MARIO_RL_LIBRARY": str(_find_library(None))})
                self.assertEqual(completed.returncode, 0, completed.stderr[-2500:])
                summary = json.loads((run / "training_summary.json").read_text(encoding="utf-8"))
                self.assertGreater(summary["optimizer_updates"], 0)
                self.assertEqual(summary["task_signature"]["observation_shape"], [69])
                self.assertEqual(summary["task_signature"]["task"]["action_history"], "requested")
