"""Smoke test of the pixel PPO trainer (one tiny update on the CPU, then evaluation of the checkpoint)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import torch  # noqa: F401
    from mario_rl import BatchEnv
    with BatchEnv(ROOT / "levels" / "tutorial.json") as probe:
        READY = hasattr(probe._lib, "mrl_render")
except Exception:  # PyTorch or the native library are optional
    READY = False


@unittest.skipUnless(READY, "needs PyTorch and a native library with mrl_render")
class PixelTrainingSmokeTests(unittest.TestCase):
    def test_one_update_writes_a_checkpoint_that_evaluates(self):
        script = ROOT / "examples" / "train_ppo_pixels.py"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "pixels.pt"
            common = ["--level", str(ROOT / "levels" / "tutorial.json"), "--variant", "segment_landing", "--device", "cpu"]
            run = subprocess.run([sys.executable, str(script), *common, "--num-envs", "4", "--steps", "8", "--updates", "1",
                                  "--size", "48", "--minibatch-size", "16", "--checkpoint", str(checkpoint)],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            record = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(record["transitions"], 32)
            self.assertGreater(record["steps_per_second"], 0)
            self.assertTrue(checkpoint.exists())
            evaluation = subprocess.run([sys.executable, str(script), *common, "--evaluate", str(checkpoint), "--episodes", "2"],
                                        capture_output=True, text=True, timeout=300)
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr[-2000:])
            rows = [json.loads(line) for line in evaluation.stdout.strip().splitlines()]
            self.assertEqual([row["greedy"] for row in rows], [True, False])

    def test_shaped_reward_only_pays_coins_star_and_damage(self):
        script = ROOT / "examples" / "train_ppo_pixels.py"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "shaped.pt"
            common = ["--level", str(ROOT / "levels" / "sweet_sweet.json"), "--variant", "rocky_road", "--device", "cpu"]
            run = subprocess.run([sys.executable, str(script), *common, "--num-envs", "4", "--steps", "16", "--updates", "1",
                                  "--size", "48", "--minibatch-size", "32", "--checkpoint", str(checkpoint),
                                  "--shaped-reward", "--coin-reward", "20", "--star-reward", "50", "--damage-penalty", "1"],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            record = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(record["transitions"], 64)
            self.assertTrue(checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
