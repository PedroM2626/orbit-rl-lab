import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sunshine_rico_evidence import evidence_errors


class SunshineRicoEvidence(unittest.TestCase):
    def test_full_spawn_pilot_keeps_all_seeds_baselines_failures_and_bounded_scope(self):
        report = json.loads((ROOT / "benchmarks/sunshine_rico_pure_rl_20261125.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, report), [])
        for kind in ("training_seed", "evaluation_cell", "baseline", "archive_start", "goal", "long_course"):
            changed = copy.deepcopy(report)
            if kind == "training_seed":
                changed["runs"].pop()
            elif kind == "evaluation_cell":
                changed["results"].pop()
            elif kind == "baseline":
                row = next(r for r in changed["results"] if r["weights"] == "untrained_initial")
                row["weights"] = "trained_final"
            elif kind == "archive_start":
                changed["protocol"]["start_fraction"] = .5
            elif kind == "goal":
                row = next(r for r in changed["results"] if r["successes"])
                state = next(s for s in row["results"] if s["success"])
                state["collected"] = []
            else:
                changed["long_course_solution"] = True
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, changed))
