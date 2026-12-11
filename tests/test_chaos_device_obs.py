"""The chaos trainer's GPU observations match the NumPy tracker they replace in training.

Skipped without PyTorch with CUDA and the local clone level, which is not committed.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
from mario_rl import BatchEnv

LEVEL = ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json"
try:
    import torch

    import train_chaos_spatial_rl as chaos

    READY = torch.cuda.is_available() and LEVEL.is_file()
except ImportError:
    READY = False


@unittest.skipUnless(READY, "needs CUDA and levels/luigis_purple_coin_chaos_smg2_clones.json")
class ChaosDeviceObservationTest(unittest.TestCase):
    def test_matches_the_numpy_tracker_over_episodes(self):
        for surface in (False, True):
            with self.subTest(surface_channels=surface):
                self.compare(surface)

    def compare(self, surface, count=32, decisions=400, repeat=4):
        rng = np.random.default_rng(0)
        with BatchEnv(LEVEL, variant="scenario_2", num_envs=count, seed=1) as env:
            raw, _ = env.reset(seed=1)
            trackers = [
                cls(str(LEVEL), "scenario_2", count, surface_channels=surface)
                for cls in (chaos.SpatialMapTracker, chaos.DeviceSpatialMapTracker)
            ]
            for tracker in trackers:
                tracker.reset_all(raw)
            buffers = [np.empty((count, 20), np.float32) for _ in trackers]
            prev = np.zeros((count, 5), np.float32)
            heading = rng.integers(2, len(chaos.ACTION26), count)
            resets = 0
            for decision in range(decisions):
                host, device = (
                    chaos.build_hybrid_obs(env, tracker, raw, prev, buffer)
                    for tracker, buffer in zip(trackers, buffers)
                )
                np.testing.assert_allclose(device[0].cpu().numpy(), host[0], rtol=0, atol=1e-5)
                np.testing.assert_allclose(device[1].cpu().numpy(), host[1], rtol=0, atol=1e-6)
                np.testing.assert_allclose(device[2], host[2], rtol=0, atol=1e-4)
                np.testing.assert_array_equal(device[3], host[3])
                # Headings are held for a while, so Mario travels over coins and tiles.
                change = rng.random(count) < 0.1
                heading = np.where(change, rng.integers(2, len(chaos.ACTION26), count), heading)
                done = np.zeros(count, bool)
                for control in range(repeat):
                    table = chaos.ACTION26 if control == 0 else chaos.ACTION26_HOLD
                    raw, _, term, trunc, _ = env.step(table[heading])
                    for tracker in trackers:
                        tracker.record_substep(raw, ~done)
                    done |= term | trunc
                prev = chaos.ACTION26[heading]
                if done.any():
                    resets += int(done.sum())
                    raw, _ = env.reset_done(done, seed=decision)
                    for tracker in trackers:
                        tracker.reset_mask(done, raw)
                    prev = np.where(done[:, None], 0.0, prev).astype(np.float32)
            host_tracker = trackers[0]
            # The comparison covered what the trackers remember.
            self.assertGreater(resets, 0)
            self.assertLess(host_tracker.coin_alive.sum(), host_tracker.coin_alive.size)
            self.assertGreater(host_tracker.step_count.max(), host_tracker.clone_delay_steps.min())
            if surface:
                self.assertTrue((host_tracker.col_triggered_step >= 0).any())


if __name__ == "__main__":
    unittest.main()
