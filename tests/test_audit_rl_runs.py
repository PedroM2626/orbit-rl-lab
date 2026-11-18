"""Checkpoint audit boundaries: active logs, exact inference and native success."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]
from audit_rl_runs import latest_log, stable_bytes

TORCH = importlib.util.find_spec("torch") is not None


class AuditLogTests(unittest.TestCase):
    def test_incomplete_tail_does_not_become_a_completed_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "live.jsonl"
            payload = (
                b'{"spawn_successes":0,"archive_successes":9}\n{"spawn_successes":'
            )
            path.write_bytes(payload)
            row = latest_log(path)
            self.assertEqual(row["complete_records"], 1)
            self.assertEqual(row["latest"]["spawn_successes"], 0)
            self.assertEqual(row["latest"]["archive_successes"], 9)
            self.assertEqual(stable_bytes(path), payload)
            self.assertEqual(path.read_bytes(), payload)


@unittest.skipUnless(TORCH, "requires optional PyTorch")
class AuditPolicyTests(unittest.TestCase):
    def test_saved_ppo_adapter_matches_the_training_network(self):
        import torch
        from audit_rl_runs import frozen_logits
        from train_ppo_explore import VectorPolicy

        torch.set_num_threads(1)
        torch.manual_seed(11)
        model = VectorPolicy(64, 21, 16).eval()
        with torch.no_grad():
            model.mean.copy_(torch.randn(64))
            model.var.copy_(torch.rand(64) + 0.02)
            observation = torch.randn(5, 64) * 7
            expected = model(None, observation)[0]
            actual = frozen_logits(
                {"model": model.state_dict(), "args": {"obs": "vector"}},
                observation,
                "ppo",
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_frozen_evaluation_uses_native_success_and_preserves_sources(self):
        import torch
        from audit_rl_runs import evaluate
        from mario_rl import BatchEnv
        from train_ppo_explore import VectorPolicy

        try:
            with BatchEnv(ROOT / "levels/tutorial.json"):
                pass
        except (OSError, RuntimeError, FileNotFoundError) as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.json"
            source.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "audit",
                        "name": "Audit",
                        "spawn": {"position": [0, 0.5, 0]},
                        "bounds": {"min": [-10, -10, -10], "max": [10, 10, 10]},
                        "default_variant": "v",
                        "variants": [{"id": "v", "goal_star": "s"}],
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [10, 1, 10],
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "s",
                                "kind": "star",
                                "position": [0, 0.5, 0],
                                "radius": 1,
                            }
                        ],
                    }
                )
            )
            model = VectorPolicy(64, 21, 16)
            checkpoint = root / "policy.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "obs_dim": 64,
                    "level": "source.json",
                    "variant": "v",
                    "transitions": 123,
                },
                checkpoint,
            )
            previous = (source.read_bytes(), checkpoint.read_bytes())
            result = evaluate(root, checkpoint, "ppo", root / "eval", 2, 5, 0)
            self.assertEqual(result["successes"], 2)
            self.assertEqual(result["external_caps"], 0)
            self.assertEqual(result["checkpoint_transitions"], 123)
            self.assertFalse(result["archive_starts_used"])
            self.assertFalse(result["historical_training_level_hash_available"])
            self.assertEqual(previous, (source.read_bytes(), checkpoint.read_bytes()))
            with self.assertRaises(FileExistsError):
                evaluate(root, checkpoint, "ppo", root / "eval", 2, 5, 0)


if __name__ == "__main__":
    unittest.main()
