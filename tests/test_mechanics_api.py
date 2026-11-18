"""Extended controls and mechanics observations through the public native ABI."""

import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
try:
    from mario_rl import BatchEnv
    from mario_rl.env import _find_library
    from mario_rl.rl_task import RLTask, TaskConfig
    from mario_rl.wrappers import action_table

    READY = _find_library(None).is_file()
except (ImportError, FileNotFoundError):
    READY = False
from test_learner_comparison import FLAT, TORCH


@unittest.skipUnless(READY, "needs Gymnasium and a built native library")
class MechanicsAPI(unittest.TestCase):
    @unittest.skipUnless(TORCH, "needs PyTorch")
    def test_both_learners_train_save_and_reload_extended_feature_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "level.json"
            d = json.loads(json.dumps(FLAT))
            d["physics_profile"] = "sunshine"
            d["fludd"] = {
                "nozzle": "hover",
                "water_max": 100,
                "switchable": True,
                "start_with_spray": True,
            }
            path.write_text(json.dumps(d))
            for algorithm in ("ppo", "btr"):
                directory = root / algorithm
                command = [
                    sys.executable,
                    str(ROOT / "examples/train_learner_comparison.py"),
                    "--algorithm",
                    algorithm,
                    "--obs",
                    "features",
                    "--actions",
                    "sunshine66",
                    "--level",
                    str(path),
                    "--variant",
                    "v",
                    "--run-dir",
                    str(directory),
                    "--device",
                    "cpu",
                    "--num-envs",
                    "2",
                    "--transitions",
                    "32",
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
                    "1",
                    "--eval-cap",
                    "4",
                ]
                run = subprocess.run(
                    command, capture_output=True, text=True, timeout=120, cwd=ROOT
                )
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])
                summary = json.loads((directory / "training_summary.json").read_text())
                self.assertGreater(summary["optimizer_updates"], 0)
                self.assertEqual(summary["task_signature"]["observation_shape"], [76])
                self.assertEqual(
                    summary["task_signature"]["action_preset"], "sunshine66"
                )
                reload = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "examples/train_learner_comparison.py"),
                        "--evaluate",
                        str(directory / "checkpoint.pt"),
                        "--device",
                        "cpu",
                        "--eval-episodes",
                        "1",
                        "--eval-cap",
                        "4",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    cwd=ROOT,
                )
                self.assertEqual(reload.returncode, 0, reload.stderr[-2000:])

    def test_extended_zero_controls_preserve_legacy_batched_trajectories(self):
        with BatchEnv(
            ROOT / "levels/tutorial.json", num_envs=3, seed=4
        ) as old, BatchEnv(ROOT / "levels/tutorial.json", num_envs=3, seed=4) as new:
            rng = np.random.default_rng(9)
            for _ in range(80):
                a = rng.uniform(-1, 1, (3, 5)).astype(np.float32)
                b = np.pad(a, ((0, 0), (0, 3)))
                for x, y in zip(old.step(a)[:4], new.step(b)[:4]):
                    np.testing.assert_array_equal(x, y)
            b[1, 6] = np.nan
            with self.assertRaises(ValueError):
                new.step(b)
            with self.assertRaises(ValueError):
                new.step(np.zeros((3, 7), dtype=np.float32))

    def test_feature_buffer_is_reusable_validated_and_does_not_serialize_json(self):
        with BatchEnv(ROOT / "levels/tutorial.json", num_envs=2) as env:
            env.state = lambda *_: (_ for _ in ()).throw(
                AssertionError("JSON must not be used")
            )
            out = np.empty((2, 12), dtype=np.float32)
            self.assertIs(env.state_features(out), out)
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue((out[:, 0:4] == 0).all())
            for wrong in (
                np.zeros((2, 11), dtype=np.float32),
                np.zeros((2, 12)),
                np.zeros((12, 2), dtype=np.float32).T,
            ):
                with self.assertRaises(ValueError):
                    env.state_features(wrong)
            alias = env.observations.reshape(-1)[:24].reshape(2, 12)
            with self.assertRaises(ValueError):
                env.state_features(alias)

    def test_feature_task_preserves_actual_successor_at_reset_and_records_action_layout(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "level.json"
            d = json.loads(json.dumps(FLAT))
            d["physics_profile"] = "sunshine"
            d["fludd"] = {
                "nozzle": "hover",
                "water_max": 100,
                "start_with_spray": True,
                "switchable": True,
            }
            path.write_text(json.dumps(d))
            with RLTask(
                path,
                Path(tmp) / "run",
                TaskConfig(
                    num_envs=2,
                    observation="features",
                    action_preset="sunshine33",
                    start_fraction=1,
                ),
                {"idle_steps": 1, "goal_progress": {"weight": 0}},
            ) as task:
                self.assertEqual(task.table.shape, (33, 8))
                self.assertEqual(task.observation.shape, (2, 76))
                self.assertEqual(task.signature["action_preset"], "sunshine33")
                # Last labels spray at several pitches. Tank decreases in the
                # returned successor and resets only in the next observation.
                _, _, successor, term, trunc, _ = task.step(np.full(2, 32))
                self.assertTrue(trunc.all() and not term.any())
                self.assertTrue((successor[:, 65] < task.observation[:, 65]).all())
                self.assertTrue((successor[:, 17] < task.observation[:, 17]).all())

    def test_extended_presets_keep_the_legacy_prefix(self):
        base = action_table("compact21")
        for name, width, size in [
            ("platformer54", 5, 54),
            ("sunshine33", 8, 33),
            ("sunshine66", 8, 66),
        ]:
            table = action_table(name)
            self.assertEqual(table.shape, (size, width))
            np.testing.assert_array_equal(table[:21, :5], base)
            self.assertTrue(np.isfinite(table).all())
        self.assertTrue(
            (
                (action_table("platformer54")[:, 2] > 0)
                & (action_table("platformer54")[:, 3] > 0)
            ).any()
        )


if __name__ == "__main__":
    unittest.main()
