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
    from mario_rl.build import recorded_replays_available

    sys.path.insert(0, str(ROOT / "tools"))
    from verify_sequences import saved_controls

    READY = _find_library(None).is_file() and recorded_replays_available()
except (ImportError, FileNotFoundError):
    READY = False


@unittest.skipUnless(READY, "open-loop recordings require the GNU Windows replay target")
class CourseSequences(unittest.TestCase):
    def test_saved_courses_finish_from_spawn_in_eight_seeded_replays(self):
        for name in (
            "twisty_spinning_spinning",
            "twisty_double_time",
            "ttc_ds_get_a_hand_stopped",
            "ttc_n64_roll_into_the_cage_stopped",
        ):
            with self.subTest(sequence=name):
                sequence = json.loads(
                    (ROOT / "examples/sequences" / f"{name}.json").read_text()
                )
                controls = saved_controls(sequence)
                with BatchEnv(
                    ROOT / sequence["level"],
                    variant=sequence["variant"],
                    num_envs=8,
                    seed=0,
                ) as env:
                    for control in controls:
                        actions = np.repeat(control[None, :], 8, axis=0)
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
