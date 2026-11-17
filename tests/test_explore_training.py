"""Smoke test of the pure-RL explore trainer (PPO + self-discovered start archive) on the CPU."""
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
        READY = hasattr(probe._lib, "mrl_snapshot") and hasattr(probe._lib, "mrl_render")
except Exception:  # PyTorch or the native library are optional
    READY = False


@unittest.skipUnless(READY, "needs PyTorch and a native library with snapshots and mrl_render")
class ExploreTrainingSmokeTests(unittest.TestCase):
    def run_script(self, *args):
        script = ROOT / "examples" / "train_ppo_explore.py"
        run = subprocess.run([sys.executable, str(script), "--level", str(ROOT / "levels" / "sweet_sweet.json"),
                              "--variant", "rocky_road", "--device", "cpu", *args],
                             capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        return [json.loads(line) for line in run.stdout.strip().splitlines()]

    def test_training_fills_the_archive_and_the_checkpoint_evaluates(self):
        for obs in ("vector", "hybrid"):
            with self.subTest(obs=obs), tempfile.TemporaryDirectory() as folder:
                checkpoint = Path(folder) / "explore.pt"
                rows = self.run_script("--obs", obs, "--size", "48", "--num-envs", "4", "--steps", "16", "--updates", "2",
                                       "--minibatch-size", "32", "--segment", "8", "--checkpoint", str(checkpoint),
                                       # a tiny idle limit ends the spawn episodes, so the archive restarts run too
                                       "--reward", json.dumps({"goal_progress": {"mode": "best"}, "idle_steps": 3}))
                self.assertEqual(rows[-1]["transitions"], 128)
                self.assertGreater(rows[-1]["archive_cells"], 0)
                self.assertGreater(rows[-1]["archive_episodes"], 0)  # segments that started from the archive ended
                derived = json.loads((Path(folder) / "sweet_sweet_rocky_road_rl.json").read_text(encoding="utf8"))
                variant = next(v for v in derived["variants"] if v["id"] == "rocky_road")
                self.assertEqual(variant["reward"]["goal_progress"]["mode"], "best")
                evaluation = self.run_script("--evaluate", str(checkpoint), "--episodes", "2", "--eval-cap", "40")
                self.assertEqual([row["greedy"] for row in evaluation], [True, False])
                self.assertIn("closest_goal_distance_m", evaluation[0])


if __name__ == "__main__":
    unittest.main()
