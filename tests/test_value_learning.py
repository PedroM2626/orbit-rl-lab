"""Numerical/boundary checks for the independent value-based learner."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from mario_rl.value_learning import (
        NStep,
        Replay,
        QuantileQ,
        ValueAgent,
        ValueConfig,
        munchausen_target,
        quantile_loss,
    )
    from mario_rl.policy_baseline import advantages


@unittest.skipUnless(TORCH, "needs the train extra")
class ValueLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_terminal_nstep_flushes_without_mixing_environment_streams(self):
        queue = NStep(2, n=3, gamma=0.5)
        a = np.array([1], np.float32)
        b = np.array([2], np.float32)
        c = np.array([3], np.float32)
        self.assertEqual(queue.append(0, a, 0, 2, b, False, False), [])
        self.assertEqual(queue.append(1, a * 10, 1, 99, b * 10, False, False), [])
        result = queue.append(0, b, 0, 4, c, True, False)
        self.assertEqual(len(result), 2)
        self.assertEqual([x[2] for x in result], [4, 4])
        self.assertEqual([x[4] for x in result], [0, 0])
        np.testing.assert_array_equal(result[0][3], c)
        self.assertEqual(len(queue.queues[1]), 1)
        result = queue.append(0, a, 0, 1, b, False, True)
        self.assertEqual(result[0][4], 0.5)
        self.assertEqual(result[0][2], 1)

    def test_truncation_bootstraps_its_successor_and_never_crosses_the_reset(self):
        queue = NStep(1, n=3, gamma=0.5)
        x = np.array([0], np.float32)
        queue.append(0, x, 0, 2, x + 1, False, False)
        rows = queue.append(0, x + 1, 0, 4, x + 2, False, True)
        self.assertEqual([r[4] for r in rows], [0.25, 0.5])
        self.assertEqual([r[2] for r in rows], [4, 4])
        np.testing.assert_array_equal(rows[0][3], [2])

    def test_priorities_sample_only_initialized_leaves_and_duplicates_take_the_max(
        self,
    ):
        replay = Replay(5, (1,), alpha=1)
        for i in range(2):
            replay.add((np.array([i]), 0, 0, np.array([i + 1]), 0.9))
        replay.priorities(np.array([1, 1]), np.array([100.0, 1.0]))
        index, batch = replay.sample(1000, 0.4, np.random.default_rng(1))
        self.assertTrue(set(index) <= set([0, 1]))
        self.assertGreater((index == 1).mean(), 0.95)
        self.assertTrue(np.isfinite(batch[-1]).all())
        self.assertAlmostEqual(replay.tree[1], 101, places=4)
        with self.assertRaises(ValueError):
            replay.priorities(np.array([0]), np.array([np.nan]))

    def test_image_memory_limit_is_checked_before_allocating(self):
        with self.assertRaises(ValueError):
            Replay(1000000, (4, 84, 84), np.uint8, max_bytes=1024**3)

    def test_munchausen_target_matches_entropy_formula_and_terminal_mask(self):
        current = torch.zeros(2, 2)
        successor = torch.zeros(2, 3, 2)
        action = torch.tensor([0, 1])
        reward = torch.tensor([2.0, 3.0])
        discount = torch.tensor([0.0, 0.5])
        target = munchausen_target(
            current, successor, action, reward, discount, alpha=0.9, temperature=0.03
        )
        entropy = 0.03 * np.log(2)
        expected = torch.tensor(
            [2 - 0.9 * entropy, 3 - 0.9 * entropy + 0.5 * entropy], dtype=torch.float32
        )
        torch.testing.assert_close(target, expected[:, None].expand(-1, 3))
        zeros = quantile_loss(
            torch.zeros(2, 4), torch.zeros(2, 5), torch.full((2, 4), 0.5)
        )
        torch.testing.assert_close(zeros, torch.zeros(2))

    def test_ppo_bootstraps_truncation_without_borrowing_the_next_episodes_return(self):
        rewards = np.array([[1], [1]], np.float32)
        values = np.array([[2], [100]], np.float32)
        successor = np.array([[3], [4]], np.float32)
        term = np.array([[False], [False]])
        trunc = np.array([[True], [True]])
        result = advantages(rewards, values, successor, term, trunc, gamma=0.5)
        np.testing.assert_allclose(result[:, 0], [0.5, -97])
        term[0] = True
        self.assertEqual(
            advantages(rewards, values, successor, term, trunc, gamma=0.5)[0, 0], -1
        )

    def test_vector_agent_learns_a_terminal_reward_preference(self):
        torch.manual_seed(0)
        agent = ValueAgent(
            (3,),
            2,
            ValueConfig(
                hidden=32,
                batch_size=16,
                lr=0.003,
                quantiles=8,
                target_interval=10,
                noisy=False,
                spectral=False,
                munchausen=False,
            ),
        )
        replay = Replay(64, (3,), alpha=0.2)
        for i in range(64):
            replay.add((np.zeros(3), i % 2, float(i % 2 == 0), np.zeros(3), 0))
        rng = np.random.default_rng(0)
        for _ in range(100):
            report = agent.update(replay, rng)
        self.assertTrue(np.isfinite(report["loss"]))
        self.assertEqual(
            agent.act(np.zeros((1, 3), np.float32), deterministic=True)[0], 0
        )
        q = agent.online.expected(torch.zeros(1, 3), deterministic=True)
        self.assertGreater(float((q[0, 0] - q[0, 1]).detach()), 0.5)

    def test_pixel_iqn_and_noisy_spectral_update_are_finite(self):
        torch.manual_seed(1)
        model = QuantileQ((4, 48, 48), 3, hidden=32)
        output = model(torch.zeros(2, 4, 48, 48, dtype=torch.uint8), torch.rand(2, 8))
        self.assertEqual(output.shape, (2, 8, 3))
        agent = ValueAgent(
            (4,), 3, ValueConfig(hidden=32, batch_size=4, target_interval=1)
        )
        replay = Replay(8, (4,))
        for i in range(8):
            replay.add((np.zeros(4), i % 3, 1, np.ones(4), 0.99))
        result = agent.update(replay, np.random.default_rng(0))
        self.assertTrue(np.isfinite(result["loss"]))
        for key, value in agent.online.state_dict().items():
            torch.testing.assert_close(value, agent.target.state_dict()[key])


if __name__ == "__main__":
    unittest.main()
