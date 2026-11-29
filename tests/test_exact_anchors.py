import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.anchors import ExactAnchorBank, ExactCurriculumEnv


class ExactAnchorTests(unittest.TestCase):
    def test_exact_curriculum_retains_the_demonstrations_clock_and_episode_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "id": "flat",
                        "name": "Flat",
                        "spawn": {"position": [0, 0.5, 0]},
                        "bounds": {"min": [-30, -10, -30], "max": [30, 20, 30]},
                        "default_variant": "v",
                        "variants": [{"id": "v", "goal_star": "star"}],
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [40, 1, 40],
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "star",
                                "kind": "star",
                                "position": [0, 0.6, 9],
                                "radius": 0.7,
                            }
                        ],
                    }
                )
            )
            sequence = {"preset": "compact21", "hold": 1, "actions": [1] * 120}
            with ExactAnchorBank(path, "v", sequence, every=10) as bank:
                env = ExactCurriculumEnv(bank, min_episodes=1, window=1)
                try:
                    obs, info = env.reset(options={"anchor": "step_000010"})
                    with BatchEnv(path, variant="v") as reference:
                        for _ in range(10):
                            reference.step([[0, 1, 0, 0, 0]])
                        np.testing.assert_array_equal(obs, reference.observations[0])
                        self.assertEqual(env.env.native.state(), reference.state())
                    while True:
                        _, _, term, trunc, info = env.step([0, 1, 0, 0, 0])
                        if term or trunc:
                            break
                    self.assertTrue(info["success"])
                    with self.assertRaises(RuntimeError):
                        env.step([0, 0, 0, 0, 0])
                finally:
                    env.close()

            continuous = {"hold": 2, "controls": [[0, 1, 0, 0, 0, 0, 0, 0]] * 60}
            with ExactAnchorBank(path, "v", continuous, steps=[7, 15]) as bank:
                self.assertEqual(
                    bank.steps, {"full_start": 0, "step_000007": 7, "step_000015": 15}
                )
                with BatchEnv(path, variant="v", num_envs=2) as batch:
                    bank.restore(batch, "step_000015", mask=[False, True])
                    self.assertEqual(batch.state(0)["steps"], 0)
                    self.assertEqual(batch.state(1)["steps"], 15)
                    env = ExactCurriculumEnv(bank)
                    try:
                        observation, _ = env.reset(options={"anchor": "step_000015"})
                        np.testing.assert_array_equal(observation, batch.observations[1])
                        self.assertEqual(env.action_space.shape, (8,))
                        env.step(continuous["controls"][0])
                    finally:
                        env.close()
            with self.assertRaisesRegex(ValueError, "must precede the finish"):
                ExactAnchorBank(path, "v", continuous, steps=[1000])


if __name__ == "__main__":
    unittest.main()
