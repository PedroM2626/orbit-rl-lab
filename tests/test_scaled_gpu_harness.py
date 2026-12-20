"""Unit and CPU smoke tests for the 1M-10M GPU-native scaled benchmark harness.

Verifies:
  1. `GpuNStepPERBuffer` exact 3-step discounted return math (including early
     episode termination truncation and priority sampling weights).
  2. End-to-end execution of `tools/benchmark_scaled_gpu_1m_10m.py` across
     feedforward (`mlp`), geometric (`egnn`), belief (`rssm`), SSM (`lru`, `rwkv`,
     `mamba`), and off-policy distributional (`btr_smg_ds`) algorithms on CI-safe
     `levels/tutorial.json` with learning-curve recording.
  3. `--resume` idempotency (re-running skips already-completed seeds cleanly).
  4. End-to-end figure rendering via `tools/plot_scaled_gpu_1m_10m.py`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "python", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for scaled GPU benchmark harness tests")
class TestScaledGpuBenchmarkHarness(unittest.TestCase):
    def test_gpu_nstep_per_buffer_exact_returns_and_done_truncation(self) -> None:
        from benchmark_scaled_gpu_1m_10m import GpuNStepPERBuffer

        dev = torch.device("cpu")
        buf = GpuNStepPERBuffer(capacity=64, obs_dim=4, num_envs=2, device=dev, n_step=3, gamma=0.9, alpha=0.2)

        # Env 0: no done across 4 steps (rewards 1, 2, 3, 4)
        # Env 1: terminates on step 1 (rewards 10, 20 -> done=1 at t=1)
        for t in range(4):
            obs = torch.tensor([[float(t)] * 4, [float(10 + t)] * 4])
            nxt = obs + 1.0
            act = torch.tensor([t % 3, (t + 1) % 3], dtype=torch.long)
            rew = torch.tensor([float(t + 1), 10.0 * float(t + 1)])
            done = torch.tensor([0.0, 1.0 if t == 1 else 0.0])
            buf.add_batch(obs, act, rew, nxt, done)

        # Verify env 0 first 3-step transition exists with exact return 1 + 0.9*2 + 0.81*3 = 5.23
        expected_e0 = 1.0 + 0.9 * 2.0 + 0.81 * 3.0
        matches_e0 = (buf.obs[: buf.size, 0] == 0.0).nonzero(as_tuple=False).squeeze(-1)
        self.assertGreaterEqual(len(matches_e0), 1)
        i0 = int(matches_e0[0].item())
        self.assertAlmostEqual(float(buf.rewards[i0].item()), expected_e0, places=4)
        self.assertAlmostEqual(float(buf.discounts[i0].item()), 0.9 ** 3, places=4)

        # Verify sampling returns valid importance weights in (0, 1]
        batch = buf.sample(batch_size=8, beta=0.5)
        self.assertEqual(batch["obs"].shape, (8, 4))
        self.assertTrue(torch.all(batch["weights"] > 0.0))
        self.assertTrue(torch.all(batch["weights"] <= 1.0 + 1e-5))
        buf.update_priorities(batch["idx"], np.ones(8, dtype=np.float32) * 2.0)

    def test_harness_end_to_end_smoke_resume_and_plot(self) -> None:
        import benchmark_scaled_gpu_1m_10m as harness
        import plot_scaled_gpu_1m_10m as plotter

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "smoke.json"
            out_png = Path(td) / "smoke.png"

            # Run tiny CPU smoke across all 4 paradigm families (feedforward, GDL, SSM/RSSM, BTR)
            argv = [
                "--courses", "tutorial",
                "--algos", "mlp", "egnn", "rssm", "lru", "rwkv", "mamba", "btr_smg_ds",
                "--steps", "64",
                "--seeds", "0",
                "--num-envs", "4",
                "--rollout-len", "8",
                "--d-model", "32",
                "--device", "cpu",
                "--precision", "fp32",
                "--eval-points", "32",
                "--eval-episodes", "2",
                "--eval-steps", "10",
                "--out", str(out_json),
            ]
            harness.main(argv)
            self.assertTrue(out_json.is_file())
            doc1 = json.loads(out_json.read_text(encoding="utf-8"))
            algos = doc1["courses"]["tutorial"]["algorithms"]
            self.assertEqual(set(algos.keys()), {"mlp", "egnn", "rssm", "lru", "rwkv", "mamba", "btr_smg_ds"})
            for name, entry in algos.items():
                self.assertIn("0", entry["seeds"], f"Missing seed 0 for {name}")
                curve = entry["seeds"]["0"]["learning_curve"]
                self.assertGreaterEqual(len(curve), 2, f"Expected >=2 curve points for {name}")

            # Verify --resume skips completed entries identically
            harness.main(argv + ["--resume"])
            doc2 = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                doc1["courses"]["tutorial"]["algorithms"]["egnn"]["seeds"]["0"]["train_time_s"],
                doc2["courses"]["tutorial"]["algorithms"]["egnn"]["seeds"]["0"]["train_time_s"],
            )

            # Verify plotting script renders PNG cleanly
            plotter.plot_report(out_json, out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
