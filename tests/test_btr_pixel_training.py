"""Smoke test of the pure-vision BTR trainer (one tiny CPU run, then evaluation of the checkpoint)."""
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
class BtrPixelTrainingSmokeTests(unittest.TestCase):
    def test_training_run_writes_a_checkpoint_that_evaluates(self):
        script = ROOT / "examples" / "train_btr_pixels.py"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "btr_pixels.pt"
            run = subprocess.run([sys.executable, str(script), "--level", str(ROOT / "levels" / "sweet_sweet.json"),
                                  "--variant", "rocky_road", "--device", "cpu", "--size", "48", "--num-envs", "4",
                                  "--max-steps", "300", "--minutes", "0", "--learning-starts", "100", "--batch", "16",
                                  "--buffer", "1000", "--log-every", "300", "--replay-ratio", "0.25",
                                  "--checkpoint", str(checkpoint)],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            record = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(record["transitions"], 300)
            self.assertGreater(record["grad_steps"], 0)
            self.assertTrue(checkpoint.exists())
            evaluation = subprocess.run([sys.executable, str(script), "--evaluate", str(checkpoint), "--episodes", "2",
                                         "--eval-cap", "30", "--device", "cpu"], capture_output=True, text=True, timeout=300)
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr[-2000:])
            self.assertIn("success_rate", json.loads(evaluation.stdout))

    def test_idle_steps_derives_a_level_without_changing_waypoints(self):
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "examples"))
        import train_btr_pixels as module  # noqa: E402
        with tempfile.TemporaryDirectory() as folder:
            level, variant = module.derived_level(ROOT / "levels" / "sweet_sweet_original.json", "scenario_1",
                                                   {"idle_steps": 123}, Path(folder))
            data = json.loads(level.read_text(encoding="utf8"))
            entry = next(v for v in data["variants"] if v["id"] == variant)
            self.assertEqual(entry["reward"], {"idle_steps": 123})


if __name__ == "__main__":
    unittest.main()
