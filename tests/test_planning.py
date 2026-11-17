import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.planning import ReferenceTrace, ReplanningExpert
from mario_rl.wrappers import action_table


class PlanningTests(unittest.TestCase):
    def test_branching_matches_reference_without_advancing_source(self):
        with BatchEnv(ROOT / "levels/tutorial.json") as source:
            table = action_table("compact21")
            frames = [source.observations[0].copy()]
            with source.snapshot() as saved:
                for _ in range(6):
                    source.step(table[3][None, :])
                    frames.append(source.observations[0].copy())
                source.restore(saved)
                before = source.state()
                reference = ReferenceTrace(
                    np.full(6, 3), np.array(frames), 3600, "compact21"
                )
                with ReplanningExpert(
                    ROOT / "levels/tutorial.json",
                    "",
                    reference,
                    population=22,
                    horizon=6,
                ) as expert:
                    chosen, diagnostic = expert.choose(saved, source.observations[0])
                    self.assertEqual(chosen, 3)
                    self.assertEqual(diagnostic["reference_step"], 0)
                self.assertEqual(before, source.state())

    def test_rejects_incomplete_or_invalid_reference(self):
        for sequence in (
            {"hold": 0, "actions": [0]},
            {"hold": 1, "actions": [99]},
            {"hold": 1, "actions": [0]},
        ):
            with self.assertRaises(ValueError):
                ReferenceTrace.collect(ROOT / "levels/tutorial.json", "", sequence)


if __name__ == "__main__":
    unittest.main()
