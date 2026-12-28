import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mle_eval", ROOT / "tools/mle_eval.py")
mle_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mle_eval)


class FakeBridge:
    def __init__(self, states):
        self.states = list(states)
        self.idx = 0
        self.modes = []
        self.actions = []
        self.resets = 0

    def set_mode(self, active, game=""):
        self.modes.append((active, game))
        return {"active": active, "game": game}

    def get_state(self, game="galaxy"):
        s = self.states[min(self.idx, len(self.states) - 1)]
        self.idx += 1
        return s

    def send_action(self, game, action):
        self.actions.append((game, tuple(action)))
        return {"ok": True}

    def reset(self, game, stage="", scenario=1):
        self.resets += 1
        self.idx = 0
        return {"ok": True}


class MleEvalTests(unittest.TestCase):
    def test_wilson_matches_expected_bounds(self):
        lo, hi = mle_eval.wilson(30, 32)
        self.assertGreater(lo, 0.78)
        self.assertLess(lo, 0.85)
        self.assertGreater(hi, 0.96)
        self.assertLessEqual(hi, 1.0)
        self.assertEqual(mle_eval.wilson(0, 0), (0.0, 0.0))

    def test_evaluate_enforces_mode_lock_and_writes_summary(self):
        states = [
            {"stage": "Test", "position": [0, 0, 0], "complete": False, "dead": False, "health": None},
            {"stage": "Test", "position": [1, 0, 0], "complete": False, "dead": False, "health": None},
            {"stage": "Test", "position": [2, 0, 0], "complete": True, "dead": False, "health": None},
        ]
        bridge = FakeBridge(states)
        with tempfile.TemporaryDirectory() as tmp:
            summary = mle_eval.evaluate(
                bridge,
                "galaxy",
                lambda _s: ["w", "space"],
                trials=2,
                stage="Test",
                step_dt=0.0,
                output=Path(tmp),
            )
            self.assertEqual(summary["trials"], 2)
            self.assertEqual(summary["successes"], 2)
            self.assertEqual(summary["deaths"], 0)
            self.assertEqual(summary["success_rate"], 1.0)
            self.assertEqual(bridge.modes, [(True, "galaxy"), (False, "galaxy")])
            self.assertEqual(bridge.resets, 2)
            self.assertEqual(len(bridge.actions), 4)
            saved = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["format"], "mle-eval-summary")
            self.assertTrue((Path(tmp) / "trial_000.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
