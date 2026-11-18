"""Native full-start reachability checks; these searched controls are not RL training data."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
try:
    from mario_rl import BatchEnv
    from mario_rl.env import _find_library
    from mario_rl.wrappers import action_table

    READY = _find_library(None).is_file()
except (ImportError, FileNotFoundError):
    READY = False


@unittest.skipUnless(READY, "needs Gymnasium and a built native library")
class TwistySequences(unittest.TestCase):
    def test_both_original_missions_finish_from_spawn_in_eight_seeded_replays(self):
        for name in ("twisty_spinning_spinning", "twisty_double_time"):
            with self.subTest(sequence=name):
                sequence = json.loads(
                    (ROOT / "examples/sequences" / f"{name}.json").read_text()
                )
                table = action_table(sequence["preset"])
                with BatchEnv(
                    ROOT / sequence["level"],
                    variant=sequence["variant"],
                    num_envs=8,
                    seed=0,
                ) as env:
                    for macro in sequence["actions"]:
                        actions = np.repeat(table[macro][None, :], 8, axis=0)
                        for _ in range(sequence["hold"]):
                            env.step(actions)
                        if (env.terminated | env.truncated).all():
                            break
                    for i in range(8):
                        state = env.state(i)
                        self.assertTrue(state["success"], (i, state["position"]))
                        self.assertEqual(state["steps"], sequence["steps"])
                        self.assertEqual(state["stars"], 1)


if __name__ == "__main__":
    unittest.main()
