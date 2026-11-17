"""Running observation normalizer used by examples/train_ppo.py (needs torch)."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
try:
    import torch
    from train_ppo import ActorCritic
except ImportError:  # optional training dependency
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class NormalizerTests(unittest.TestCase):
    def test_streaming_statistics_match_numpy_and_enable_normalization(self):
        rng = np.random.default_rng(0)
        data = rng.normal(3.0, 2.0, size=(500, 4)).astype(np.float32)
        model = ActorCritic(4, 2, hidden=8)
        sample = torch.as_tensor(data[:10])
        self.assertTrue(torch.equal(model.normalize(sample), sample), "identity until enabled")
        for chunk in np.array_split(data, 7):
            model.update_obs_stats(torch.as_tensor(chunk))
        np.testing.assert_allclose(model.obs_mean.numpy(), data.mean(0), rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(model.obs_var.numpy(), data.var(0), rtol=1e-3, atol=1e-3)
        normalized = model.normalize(torch.as_tensor(data)).numpy()
        self.assertLess(abs(float(normalized.mean())), .05)
        self.assertAlmostEqual(float(normalized.std()), 1.0, delta=.05)

    def test_legacy_checkpoints_without_normalizer_still_load(self):
        source = ActorCritic(4, 2, hidden=8)
        legacy = {k: v for k, v in source.state_dict().items() if not k.startswith("obs_")}
        target = ActorCritic(4, 2, hidden=8)
        target.load_checkpoint_state(legacy)
        self.assertFalse(bool(target.obs_norm_enabled))
        with self.assertRaises(RuntimeError):
            target.load_checkpoint_state({**legacy, "bogus": torch.zeros(1)})

    def test_normalizer_round_trips_through_state_dict(self):
        model = ActorCritic(4, 2, hidden=8)
        model.update_obs_stats(torch.arange(40, dtype=torch.float32).reshape(10, 4))
        clone = ActorCritic(4, 2, hidden=8)
        clone.load_checkpoint_state(model.state_dict())
        probe = torch.ones(3, 4)
        self.assertTrue(torch.equal(model.normalize(probe), clone.normalize(probe)))


if __name__ == "__main__":
    unittest.main()
