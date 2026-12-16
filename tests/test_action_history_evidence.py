import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from action_history_evidence import evidence_errors


class ActionHistoryEvidence(unittest.TestCase):
    def test_paired_study_keeps_capacity_initializations_seeds_and_all_failures(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/sms_rico_ex0_original.json")
        report = json.loads((ROOT / "benchmarks/rico_action_history_20261125.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, report), [])
        for kind in ("seed", "cell", "initialization", "capacity", "feedback", "scope"):
            changed = copy.deepcopy(report)
            if kind == "seed":
                changed["runs"].pop()
            elif kind == "cell":
                changed["results"].pop()
            elif kind == "initialization":
                changed["runs"][0]["initial_parameters_sha256"] = "0" * 64
            elif kind == "capacity":
                changed["runs"][0]["manifest"]["parameters"] += 1
            elif kind == "feedback":
                changed["protocol"]["history_semantics"] = "Executed inputs after corruption"
            else:
                changed["long_course_solution"] = True
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, changed))
