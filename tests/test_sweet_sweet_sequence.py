"""The stored Sweet Sweet Galaxy action sequence (found by the staged search) still collects the star."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
    from mario_rl import BatchEnv
    from mario_rl.wrappers import action_table
    from mario_rl.build import recorded_replays_available
    LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
    BatchEnv(LEVEL).close()
    READY = recorded_replays_available()
except Exception:  # NumPy, Gymnasium or the native library are optional
    READY = False


@unittest.skipUnless(READY, "open-loop recording requires the GNU Windows replay target")
class SweetSweetSequenceTests(unittest.TestCase):
    def test_the_sequence_reaches_the_star_with_all_six_electric_rails_active(self):
        sequence = json.loads((ROOT / "examples" / "sequences" / "sweet_sweet_scenario_1.json").read_text())
        table = action_table(sequence["preset"])
        with BatchEnv(LEVEL, variant="scenario_1") as env:
            env.reset(seed=0)
            for macro in sequence["actions"]:
                for _ in range(sequence["hold"]):
                    env.step(table[macro][None, :])
                    if env.terminated[0] or env.truncated[0]:
                        break
                if env.terminated[0] or env.truncated[0]:
                    break
            state = env.state(0)
        self.assertTrue(state["success"], state["position"])
        self.assertEqual(state["steps"], sequence["steps"])
        self.assertAlmostEqual(state["time"], sequence["steps"] / 30, delta=0.2)


if __name__ == "__main__":
    unittest.main()
