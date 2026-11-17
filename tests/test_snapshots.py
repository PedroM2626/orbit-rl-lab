import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import NativeError


class SnapshotTests(unittest.TestCase):
    def test_exact_replay_and_cross_batch_broadcast(self):
        with BatchEnv(ROOT / "levels/tutorial.json") as source:
            for _ in range(25):
                source.step([[1, 0, 0, 0, 0]])
            with source.snapshot() as saved:
                expected = []
                for _ in range(20):
                    o, r, t, tr, _ = source.step([[1, 0, 1, 0, 0]])
                    expected.append(tuple(x.copy() for x in (o, r, t, tr)))
                end = source.state()
                with BatchEnv(ROOT / "levels/tutorial.json", num_envs=65) as target:
                    target.restore(saved)
                    for want in expected:
                        actual = target.step(np.tile([1, 0, 1, 0, 0], (65, 1)))
                        for a, b in zip(actual[:4], want):
                            np.testing.assert_array_equal(a, np.repeat(b, 65, axis=0))
                    self.assertEqual(target.state(), end)
                    source.close()  # snapshots own the state independently
                    target.restore(saved)

    def test_mask_and_compatibility_errors_do_not_mutate_state(self):
        with BatchEnv(ROOT / "levels/tutorial.json", num_envs=2) as env:
            with env.snapshot() as saved:
                env.step([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
                other = env.state(1)
                env.restore(saved, [True, False])
                self.assertEqual(env.state(1), other)
                with BatchEnv(
                    ROOT / "levels/tutorial.json", variant="coin_route"
                ) as wrong:
                    before = wrong.state()
                    with self.assertRaises(NativeError):
                        wrong.restore(saved)
                    self.assertEqual(before, wrong.state())
            with self.assertRaises(ValueError):
                env.restore(saved)


if __name__ == "__main__":
    unittest.main()
