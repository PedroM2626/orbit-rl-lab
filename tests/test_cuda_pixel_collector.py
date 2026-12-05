"""Integration and parity tests for CUDA pixel collection in PPO and BTR."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_CUDA = False


@unittest.skipIf(not HAS_CUDA, "CUDA-capable PyTorch is required")
class CudaPixelCollectorTests(unittest.TestCase):
    def test_batch_pixel_source_native_vs_cuda_parity_and_randomization(self):
        from mario_rl import BatchEnv
        from mario_rl.pixels import BatchPixelSource

        level = ROOT / "levels/tutorial.json"
        for channels in (1, 3):
            with BatchEnv(level, variant="main", num_envs=4, seed=0) as env:
                env.reset(seed=0)
                native_src = BatchPixelSource(env, level, "main", 64, channels, torch.device("cuda"), backend="native")
                cuda_src = BatchPixelSource(env, level, "main", 64, channels, torch.device("cuda"), backend="cuda")
                rand_src = BatchPixelSource(
                    env, level, "main", 64, channels, torch.device("cuda"),
                    backend="cuda", visual_randomization=True, seed=123,
                )
                f_nat = native_src.render()
                f_gpu = cuda_src.render()
                f_rnd = rand_src.render()
                self.assertEqual(f_nat.shape, (4, channels, 64, 64))
                self.assertEqual(f_gpu.shape, (4, channels, 64, 64))
                self.assertEqual(f_gpu.dtype, torch.uint8)
                self.assertEqual(f_gpu.device.type, "cuda")
                mae = (f_nat.float() - f_gpu.float()).abs().mean().item()
                self.assertLess(mae, 3.0, f"Native vs CUDA pixel MAE too large ({mae}) for channels={channels}")
                self.assertFalse(torch.equal(f_gpu, f_rnd))
                rand_src.reset_done(np.array([True, False, False, False]))

    def test_ppo_and_btr_pixel_collectors_run_end_to_end_with_cuda_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            ppo_ckpt = Path(tmp) / "ppo_cuda.pt"
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "examples/train_ppo_pixels.py"),
                    "--level", str(ROOT / "levels/tutorial.json"),
                    "--variant", "main",
                    "--num-envs", "4",
                    "--steps", "8",
                    "--updates", "1",
                    "--size", "64",
                    "--pixel-backend", "cuda",
                    "--visual-randomization",
                    "--device", "cuda",
                    "--checkpoint", str(ppo_ckpt),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
            self.assertTrue(ppo_ckpt.is_file())

            btr_ckpt = Path(tmp) / "btr_cuda.pt"
            btr_level = ROOT / "levels/sms_rico_ex0_original.json"
            btr_variant = "main"
            if not btr_level.is_file():
                btr_level = ROOT / "levels/sweet_sweet.json"
                btr_variant = ""
            res2 = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "examples/train_btr_pixels.py"),
                    "--level", str(btr_level),
                    "--variant", btr_variant,
                    "--num-envs", "4",
                    "--max-steps", "16",
                    "--learning-starts", "8",
                    "--per-env-buffer", "16",
                    "--batch", "4",
                    "--size", "64",
                    "--pixel-backend", "cuda",
                    "--visual-randomization",
                    "--no-cuda-graph",
                    "--device", "cuda",
                    "--checkpoint", str(btr_ckpt),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr or res2.stdout)
            self.assertTrue(btr_ckpt.is_file())


if __name__ == "__main__":
    unittest.main()
