"""Recurrent credit assignment, reset boundaries and native PPO integration."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
TORCH = importlib.util.find_spec("torch") is not None
READY = False
if TORCH:
    import torch
    from mario_rl.policy_baseline import PolicyAgent, PolicyConfig, RecurrentActorCritic

    try:
        from mario_rl.env import _find_library

        READY = _find_library(None).is_file()
    except (ImportError, FileNotFoundError):
        pass


@unittest.skipUnless(TORCH, "needs optional PyTorch")
class RecurrentPolicyTests(unittest.TestCase):
    def test_future_credit_reaches_the_cue_but_stops_at_episode_reset(self):
        torch.manual_seed(3)
        model = RecurrentActorCritic((8,), 3, hidden=8)
        model.encoder = torch.nn.Identity()
        observations = torch.ones((4, 1, 8), requires_grad=True)
        reset = torch.zeros((4, 1), dtype=torch.bool)
        _, value = model.sequence(observations, torch.zeros((1, 8)), reset)
        value[-1].sum().backward()
        self.assertGreater(float(observations.grad[0].abs().sum()), 0)
        observations.grad.zero_()
        reset[2] = True
        _, value = model.sequence(observations, torch.zeros((1, 8)), reset)
        value[-1].sum().backward()
        self.assertEqual(float(observations.grad[:2].abs().sum()), 0)
        self.assertGreater(float(observations.grad[2:].abs().sum()), 0)

    def test_terminal_memory_resets_and_partial_sequences_train(self):
        agent = PolicyAgent(
            (4,),
            3,
            PolicyConfig(
                hidden=8,
                recurrent=True,
                rollout=8,
                sequence_length=4,
                minibatch=8,
                epochs=1,
            ),
        )
        rng = np.random.default_rng(3)
        before = agent.model.memory.weight_hh.detach().clone()
        for step in range(5):
            state = np.ones((2, 4), dtype=np.float32) * step
            action = agent.act(state)
            term, trunc = np.array([step == 2, False]), np.array([False, step == 3])
            agent.observe(
                state, action, np.ones(2, dtype=np.float32), state + 0.1, term, trunc
            )
            for i in np.flatnonzero(term | trunc):
                self.assertEqual(float(agent.hidden[i].abs().sum()), 0)
        result = agent.update(rng, force=True)
        self.assertTrue(np.isfinite(result["loss"]))
        self.assertGreater(agent.updates, 0)
        self.assertFalse(torch.equal(before, agent.model.memory.weight_hh))
        self.assertEqual(agent.buffer, [])

    @unittest.skipUnless(READY, "needs native simulation")
    def test_native_avatar_recurrent_training_saves_and_evaluates_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "level.json"
            source.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "memory",
                        "name": "Memory integration",
                        "physics_profile": "galaxy",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-20, -10, -20], "max": [20, 20, 20]},
                        "default_variant": "v",
                        "variants": [{"id": "v", "goal_star": "star", "max_steps": 5}],
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [30, 1, 30],
                            }
                        ],
                        "collectibles": [
                            {"id": "star", "kind": "star", "position": [0, 0.5, 8]}
                        ],
                    }
                )
            )
            run = root / "run"
            command = [
                sys.executable,
                str(ROOT / "examples/train_learner_comparison.py"),
                "--algorithm",
                "ppo",
                "--recurrent",
                "--sequence-length",
                "4",
                "--obs",
                "avatar",
                "--level",
                str(source),
                "--variant",
                "v",
                "--run-dir",
                str(run),
                "--transitions",
                "64",
                "--num-envs",
                "2",
                "--hidden",
                "16",
                "--batch-size",
                "8",
                "--ppo-rollout",
                "8",
                "--start-fraction",
                "1",
                "--eval-episodes",
                "2",
                "--eval-cap",
                "8",
                "--device",
                "cpu",
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120
            )
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            report = json.loads((run / "training_summary.json").read_text())
            self.assertEqual(report["transitions"], 64)
            self.assertGreater(report["optimizer_updates"], 0)
            self.assertEqual(report["evaluation"]["episodes"], 2)
            self.assertEqual(report["task_signature"]["observation_shape"], [108])
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertTrue(manifest["learner"]["recurrent"])


if __name__ == "__main__":
    unittest.main()
