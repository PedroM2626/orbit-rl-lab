"""Unit and smoke tests of the BTR-style agent (sum-tree replay, quantile loss, a tiny CPU run)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))

try:
    import torch
    from mario_rl import BatchEnv
    with BatchEnv(ROOT / "levels" / "tutorial.json") as probe:
        READY = hasattr(probe._lib, "mrl_snapshot")
    import train_btr
except Exception:  # PyTorch or the native library are optional
    READY = False


@unittest.skipUnless(READY, "needs PyTorch and a native library with snapshots")
class BtrTests(unittest.TestCase):
    def test_prioritized_replay_samples_in_proportion(self):
        replay = train_btr.PrioritizedReplay(8, 2, alpha=1.0)
        replay.add(np.zeros((4, 2)), np.arange(4), np.zeros(4), np.zeros((4, 2)), np.ones(4))
        replay.update(np.arange(4), np.array([1.0, 1.0, 1.0, 7.0]))
        rng = np.random.default_rng(0)
        counts = np.bincount(np.concatenate([replay.sample(64, 0.5, rng)[0] for _ in range(50)]), minlength=4)
        self.assertAlmostEqual(counts[3] / counts.sum(), 0.7, delta=0.05)
        self.assertEqual(replay.size, 4)
        self.assertAlmostEqual(replay.tree[1], 10.0)

    def test_backward_curriculum_walks_back_along_the_discovered_path(self):
        class FakeArchive:
            cells = {k: {"elapsed": 100.0 * k, "distance": 100.0 - 10 * k, "chosen": 0} for k in range(11)}
        archive, rng = FakeArchive(), np.random.default_rng(0)
        curriculum = train_btr.BackwardCurriculum(band=150, step=200, promote=0.5, window=4)
        curriculum.start(archive)  # the cell at elapsed 1000 is within 5 m of the goal
        self.assertEqual((curriculum.lo, curriculum.hi), (850.0, 1000.0))
        self.assertIn(curriculum.choose(archive, rng)["elapsed"], (900.0, 1000.0))
        self.assertEqual(curriculum.limit(), int(150 * 1.5) + 300)
        for result in (True, False, True, False):  # 50% of 4: promoted
            curriculum.record(result)
        self.assertEqual((curriculum.lo, curriculum.hi, curriculum.moves), (650.0, 800.0, 1))
        for _ in range(4):
            curriculum.record(False)  # failures keep the band
        self.assertEqual(curriculum.hi, 800.0)
        for _ in range(4 * 10):
            curriculum.record(True)
        self.assertEqual(curriculum.lo, 0.0)  # stops once the band includes the spawn
        self.assertIn(curriculum.choose(archive, rng)["elapsed"], (0.0, 100.0))

    def test_path_mode_keeps_the_earliest_starting_success(self):
        curriculum = train_btr.BackwardCurriculum(band=150, step=60, promote=0.3, window=10)
        self.assertTrue(curriculum.offer_path([(900.0, "a"), (1000.0, "b")]))
        self.assertFalse(curriculum.offer_path([(950.0, "c"), (1000.0, "d")]))  # starts later
        self.assertTrue(curriculum.offer_path([(900.0, "e"), (990.0, "f")]))  # same start, ends sooner
        self.assertTrue(curriculum.offer_path([(100.0, "g"), (500.0, "h"), (1100.0, "i")]))
        self.assertFalse(curriculum.offer_path([]))
        curriculum.end = curriculum.hi = 1100.0
        rng = np.random.default_rng(0)
        self.assertEqual(curriculum.choose_path(rng), 2)  # band [950, 1100]
        curriculum.hi = 520.0  # band [370, 520]
        self.assertEqual(curriculum.choose_path(rng), 1)
        curriculum.hi = 60.0  # the band lies before the path: fall back to archive cells
        self.assertIsNone(curriculum.choose_path(rng))

    def test_quantile_loss_is_zero_at_the_target(self):
        taus = torch.rand(3, 5)
        values = torch.randn(3, 1).expand(3, 5)
        self.assertAlmostEqual(float(train_btr.quantile_huber(values, values, taus).sum()), 0.0, places=6)

    def test_training_run_writes_a_checkpoint_that_evaluates(self):
        script = ROOT / "examples" / "train_btr.py"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "btr.pt"
            run = subprocess.run([sys.executable, str(script), "--level", str(ROOT / "levels" / "sweet_sweet.json"),
                                  "--variant", "rocky_road", "--device", "cpu", "--num-envs", "4", "--max-steps", "600",
                                  "--minutes", "0", "--learning-starts", "200", "--batch", "16", "--buffer", "1000",
                                  "--log-every", "300", "--replay-ratio", "0.25", "--checkpoint", str(checkpoint)],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            rows = [json.loads(line) for line in run.stdout.strip().splitlines()]
            self.assertEqual(rows[-1]["transitions"], 600)
            self.assertGreater(rows[-1]["grad_steps"], 0)
            evaluation = subprocess.run([sys.executable, str(script), "--evaluate", str(checkpoint), "--episodes", "2",
                                         "--eval-cap", "30", "--device", "cpu"], capture_output=True, text=True, timeout=300)
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr[-2000:])
            self.assertIn("success_rate", json.loads(evaluation.stdout))


if __name__ == "__main__":
    unittest.main()
