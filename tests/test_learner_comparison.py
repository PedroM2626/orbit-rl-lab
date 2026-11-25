"""Matched task, reset-boundary and actual CPU training integration checks."""

import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
TORCH = importlib.util.find_spec("torch") is not None
READY = False
if TORCH:
    try:
        from mario_rl import BatchEnv
        from mario_rl.rl_task import RLTask, TaskConfig

        with BatchEnv(ROOT / "levels/sweet_sweet_original.json"):
            READY = True
    except (ImportError, OSError, RuntimeError, FileNotFoundError):
        pass

FLAT = {
    "schema_version": 1,
    "id": "control",
    "name": "Control",
    "physics_profile": "galaxy",
    "spawn": {"position": [0, 0.45, 0]},
    "bounds": {"min": [-30, -10, -30], "max": [30, 30, 30]},
    "default_variant": "v",
    "variants": [{"id": "v", "goal_star": "star", "max_steps": 120}],
    "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}],
    "collectibles": [
        {"id": "star", "kind": "star", "position": [0, 0.5, 5], "radius": 0.7}
    ],
}


@unittest.skipUnless(READY, "needs PyTorch and the native library")
class LearnerComparisonTests(unittest.TestCase):
    def test_moved_checkpoint_uses_matching_sibling_level_and_rejects_changed_copy(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_learner_comparison as trainer
        from mario_rl.policy_baseline import PolicyAgent, PolicyConfig

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            with RLTask(source, root / "original", TaskConfig(num_envs=2, start_fraction=1)) as task:
                agent = PolicyAgent((64,), len(task.table), PolicyConfig(hidden=8))
                checkpoint = task.directory / "checkpoint.pt"
                trainer.checkpoint(checkpoint, "ppo", agent, task, {})
                baseline = trainer.evaluate(checkpoint, episodes=2, cap=8)
            moved = root / "other-computer"
            moved.mkdir()
            for name in ("checkpoint.pt", "level.json"):
                shutil.copyfile(root / "original" / name, moved / name)
            (root / "original/level.json").rename(root / "original/preserved-level.json")
            replay = trainer.evaluate(moved / "checkpoint.pt", episodes=2, cap=8)
            self.assertTrue(replay["frozen_level_relocated"])
            self.assertFalse(baseline["frozen_level_relocated"])
            for key in ("action_sha256", "successes", "mean_steps", "level_sha256", "checkpoint_sha256"):
                self.assertEqual(replay[key], baseline[key])
            (moved / "level.json").write_text(json.dumps(FLAT))
            with self.assertRaisesRegex(ValueError, "frozen evaluation level has changed"):
                trainer.evaluate(moved / "checkpoint.pt", episodes=2, cap=8)

    def test_training_action_corruption_is_seeded_and_preserves_policy_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            labels = np.zeros(16, dtype=np.int64)
            recorded = []
            for name in ("first", "repeat"):
                with RLTask(
                    source, root / name,
                    TaskConfig(num_envs=16, start_fraction=1, seed=7, action_noise=1),
                ) as task:
                    table = task.table.copy()
                    with patch.object(task.env, "step", wraps=task.env.step) as native:
                        for _ in range(4):
                            task.step(labels)
                        commands = np.concatenate([c.args[0] for c in native.call_args_list])
                    recorded.append(commands)
                    self.assertFalse(np.array_equal(commands, np.tile(table[0], (64, 1))))
                    self.assertEqual(task.metrics()["random_action_draws"], 64)
                    self.assertEqual(
                        task.metrics()["changed_action_labels"],
                        int(np.any(commands != table[0], axis=1).sum()),
                    )
                    self.assertEqual(task.signature["task"]["action_noise"], 1)
                    np.testing.assert_array_equal(task.table, table)
                    np.testing.assert_array_equal(labels, np.zeros(16, dtype=int))
            np.testing.assert_array_equal(*recorded)

    def test_zero_noise_preserves_legacy_signature_and_invalid_noise_creates_no_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            config = TaskConfig(num_envs=2, start_fraction=1, seed=13)
            with RLTask(source, root / "zero", config) as task:
                # Pin the actual pre-noise/history layout, not today's dataclass.
                legacy = {
                    "variant": "v", "num_envs": 2, "observation": "vector", "action_preset": "compact21",
                    "size": 64, "stack": 4, "seed": 13, "start_fraction": 1, "archive_cell": 4.0,
                    "archive_interval": 16, "archive_limit": 2048, "segment": 600,
                    "grounded_progress": .1, "death_penalty": 1.0, "damage_penalty": 1.0,
                    "idle_penalty": 1.0, "success_bonus": 0.0, "visual_randomization": False,
                    "sensor_range": 20.0,
                }
                self.assertEqual(task.signature["task"], legacy)
                before = json.dumps(task.action_rng.bit_generator.state, sort_keys=True)
                labels = np.zeros(2, dtype=int)
                with patch.object(task.env, "step", wraps=task.env.step) as native:
                    task.step(labels)
                np.testing.assert_array_equal(native.call_args.args[0], task.table[labels])
                self.assertEqual(before, json.dumps(task.action_rng.bit_generator.state, sort_keys=True))
            for index, probability in enumerate((-0.01, 1.01, float("nan"), float("inf"))):
                directory = root / f"invalid-{index}"
                with self.assertRaisesRegex(ValueError, "action_noise"):
                    RLTask(source, directory, TaskConfig(action_noise=probability))
                self.assertFalse(directory.exists())

    def test_training_corruption_does_not_enable_evaluation_corruption(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_learner_comparison as trainer
        from mario_rl.policy_baseline import PolicyAgent, PolicyConfig

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            with RLTask(
                source, root / "task", TaskConfig(num_envs=2, start_fraction=1, action_noise=1),
            ) as task:
                agent = PolicyAgent((64,), len(task.table), PolicyConfig(hidden=8))
                checkpoint = root / "policy.pt"
                trainer.checkpoint(checkpoint, "ppo", agent, task, {})
                clean = trainer.evaluate(checkpoint, episodes=2, cap=8)
                noisy = trainer.evaluate(checkpoint, episodes=2, cap=8, action_noise=1)
                self.assertEqual(clean["training_action_noise"], 1)
                self.assertEqual(clean["action_noise"], 0)
                self.assertEqual(clean["random_action_draws"], 0)
                self.assertEqual(noisy["random_action_draws"], 16)
                self.assertGreater(noisy["changed_action_labels"], 0)

    def test_avatar_checkpoint_evaluates_the_same_108_values_as_training(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_learner_comparison as trainer
        from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
        from mario_rl.value_learning import ValueAgent, ValueConfig

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            with RLTask(
                source,
                root / "task",
                TaskConfig(num_envs=2, observation="avatar", start_fraction=1),
            ) as task:
                self.assertEqual(task.observation.shape, (2, 108))
                for algorithm in ("ppo", "btr"):
                    agent = (
                        PolicyAgent((108,), len(task.table), PolicyConfig(hidden=8))
                        if algorithm == "ppo"
                        else ValueAgent(
                            (108,), len(task.table), ValueConfig(hidden=8, quantiles=2)
                        )
                    )
                    path = root / f"{algorithm}.pt"
                    trainer.checkpoint(path, algorithm, agent, task, {})
                    result = trainer.evaluate(path, episodes=2, cap=4)
                    self.assertEqual(result["episodes"], 2)
                    self.assertEqual(result["mean_steps"], 4)
                import torch

                before = torch.random.get_rng_state().clone()
                first = trainer.evaluate(
                    root / "ppo.pt", episodes=2, cap=8, seed=11, sample=True
                )
                second = trainer.evaluate(
                    root / "ppo.pt", episodes=2, cap=8, seed=11, sample=True
                )
                other = trainer.evaluate(
                    root / "ppo.pt", episodes=2, cap=8, seed=12, sample=True
                )
                self.assertEqual(first["action_sha256"], second["action_sha256"])
                self.assertNotEqual(first["action_sha256"], other["action_sha256"])
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                noisy = trainer.evaluate(
                    root / "ppo.pt",
                    episodes=2,
                    cap=8,
                    seed=11,
                    sample=True,
                    action_noise=1,
                )
                self.assertEqual(noisy["random_action_draws"], 16)
                self.assertGreater(noisy["changed_action_labels"], 0)
                with self.assertRaises(ValueError):
                    trainer.evaluate(root / "ppo.pt", episodes=2, cap=8, randomize=True)
                btr_before = (root / "btr.pt").read_bytes()
                calls = []
                original_act = ValueAgent.act

                def record_mode(agent, observations, deterministic=False):
                    calls.append(deterministic)
                    return original_act(agent, observations, deterministic=deterministic)

                with patch.object(ValueAgent, "act", record_mode):
                    btr_first = trainer.evaluate(root / "btr.pt", episodes=2, cap=8, seed=11, noisy_network=True)
                    btr_again = trainer.evaluate(root / "btr.pt", episodes=2, cap=8, seed=11, noisy_network=True)
                self.assertTrue(calls and not any(calls))
                self.assertEqual(btr_first["action_sha256"], btr_again["action_sha256"])
                self.assertEqual(btr_first["policy"], "noisy_net")
                self.assertTrue(btr_first["network_noise"])
                self.assertEqual(btr_first["uniform_exploration_epsilon"], 0)
                self.assertEqual(btr_first["random_action_draws"], 0)
                self.assertEqual((root / "btr.pt").read_bytes(), btr_before)
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                with self.assertRaises(ValueError):
                    trainer.evaluate(root / "ppo.pt", episodes=2, cap=8, noisy_network=True)
                with self.assertRaises(ValueError):
                    trainer.evaluate(root / "btr.pt", episodes=2, cap=8, sample=True)

    def test_native_pixels_train_both_algorithms_with_uint8_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            for algorithm in ("ppo", "btr"):
                directory = root / algorithm
                command = [
                    sys.executable,
                    str(ROOT / "examples/train_learner_comparison.py"),
                    "--algorithm",
                    algorithm,
                    "--obs",
                    "pixels",
                    "--visual-randomization",
                    "--train-action-noise",
                    "1",
                    "--size",
                    "48",
                    "--stack",
                    "2",
                    "--level",
                    str(source),
                    "--variant",
                    "v",
                    "--run-dir",
                    str(directory),
                    "--device",
                    "cpu",
                    "--num-envs",
                    "2",
                    "--transitions",
                    "16",
                    "--hidden",
                    "16",
                    "--batch-size",
                    "4",
                    "--ppo-rollout",
                    "4",
                    "--learning-starts",
                    "4",
                    "--n-step",
                    "1",
                    "--replay-size",
                    "64",
                    "--replay-ratio",
                    "1",
                    "--quantiles",
                    "2",
                    "--start-fraction",
                    "1",
                    "--eval-episodes",
                    "0",
                ]
                run = subprocess.run(
                    command, capture_output=True, text=True, timeout=120
                )
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])
                result = json.loads((directory / "training_summary.json").read_text())
                self.assertGreater(result["optimizer_updates"], 0)
                self.assertEqual(result["random_action_draws"], 16)
                self.assertEqual(result["task_signature"]["task"]["action_noise"], 1)
                self.assertEqual(result["task_signature"]["observation_dtype"], "uint8")
                self.assertEqual(
                    result["task_signature"]["observation_shape"], [2, 48, 48]
                )
                self.assertTrue(
                    result["task_signature"]["task"]["visual_randomization"]
                )
                sys.path.insert(0, str(ROOT / "examples"))
                from train_learner_comparison import evaluate as frozen_evaluate

                evaluated = frozen_evaluate(
                    directory / "checkpoint.pt",
                    episodes=2,
                    cap=3,
                    randomize=True,
                    action_noise=0.05,
                )
                self.assertTrue(evaluated["visual_randomization"])
                self.assertEqual(evaluated["training_action_noise"], 1)
                self.assertEqual(evaluated["action_noise"], 0.05)

    def test_collector_returns_truncated_successor_before_the_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            path.write_text(json.dumps(FLAT))
            with RLTask(
                path,
                Path(folder) / "task",
                TaskConfig(num_envs=2, start_fraction=1),
                {"idle_steps": 1, "goal_progress": {"weight": 0}},
            ) as task:
                _, _, successor, term, trunc, ended = task.step(np.zeros(2, dtype=int))
                self.assertTrue(trunc.all())
                self.assertFalse(term.any())
                self.assertTrue((successor[:, 17] < task.observation[:, 17]).all())
                self.assertEqual(task.stats["full_start_episodes"], 2)
                self.assertEqual(task.stats["archive_episodes"], 0)
                self.assertTrue(all(not e["success"] for e in ended))

    def test_archive_starts_are_recorded_separately_from_full_start_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            path.write_text(json.dumps(FLAT))
            with RLTask(
                path,
                Path(folder) / "task",
                TaskConfig(num_envs=2, start_fraction=0, segment=2, archive_interval=1),
                {"idle_steps": 4, "goal_progress": {"weight": 0}},
            ) as task:
                for _ in range(9):
                    task.step(np.zeros(2, dtype=int))
                self.assertGreater(len(task.archive), 0)
                self.assertGreater(task.stats["archive_episodes"], 0)
                self.assertEqual(task.stats["full_start_successes"], 0)

    def test_both_learners_train_save_and_evaluate_the_same_frozen_task(self):
        from compare_learners import comparable

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(json.dumps(FLAT))
            manifests = []
            for algorithm in ("ppo", "btr"):
                directory = root / algorithm
                command = [
                    sys.executable,
                    str(ROOT / "examples/train_learner_comparison.py"),
                    "--algorithm",
                    algorithm,
                    "--level",
                    str(source),
                    "--variant",
                    "v",
                    "--run-dir",
                    str(directory),
                    "--device",
                    "cpu",
                    "--num-envs",
                    "2",
                    "--transitions",
                    "128",
                    "--hidden",
                    "32",
                    "--batch-size",
                    "8",
                    "--ppo-rollout",
                    "8",
                    "--learning-starts",
                    "8",
                    "--replay-size",
                    "128",
                    "--quantiles",
                    "4",
                    "--start-fraction",
                    "1",
                    "--eval-episodes",
                    "2",
                    "--eval-cap",
                    "20",
                ]
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=120
                )
                self.assertEqual(result.returncode, 0, result.stderr[-3000:])
                summary = json.loads((directory / "training_summary.json").read_text())
                self.assertEqual(summary["transitions"], 128)
                self.assertGreater(summary["optimizer_updates"], 0)
                self.assertEqual(summary["evaluation"]["start"], "full_spawn")
                self.assertFalse(summary["evaluation"]["archive_used"])
                manifests.append(json.loads((directory / "manifest.json").read_text()))
                evaluate = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "examples/train_learner_comparison.py"),
                        "--evaluate",
                        str(directory / "checkpoint.pt"),
                        "--device",
                        "cpu",
                        "--eval-episodes",
                        "2",
                        "--eval-cap",
                        "20",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(evaluate.returncode, 0, evaluate.stderr[-2000:])
            comparable(*manifests)
            changed = json.loads(json.dumps(manifests[1]))
            changed["task_signature"]["task"]["start_fraction"] = 0.2
            with self.assertRaises(ValueError):
                comparable(manifests[0], changed)

    def test_recorded_waypoints_are_rejected_and_existing_runs_are_not_overwritten(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            data = json.loads(json.dumps(FLAT))
            data["waypoints"] = [{"id": "human"}]
            source.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                RLTask(source, root / "task", TaskConfig())
            source.write_text(json.dumps(FLAT))
            with self.assertRaises(FileExistsError):
                RLTask(source, root / "task", TaskConfig())


if __name__ == "__main__":
    unittest.main()
