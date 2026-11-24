"""Finite study coverage and immutable record checks; no training in this test."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from action_noise_evidence import evidence_errors


class ActionNoiseEvidenceTests(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/tutorial_action_noise_20261124.json").read_text())

    def test_complete_record_passes_and_fabricated_outcomes_or_summary_fail(self):
        measured = self.report()
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("success", "clean", "state", "summary", "checkpoint"):
            report = copy.deepcopy(measured)
            if kind == "success":
                report["results"][0]["successes"] += 1
            elif kind == "clean":
                report["results"][0]["clean_successes"] += 1
            elif kind == "state":
                report["results"][0]["results"][0]["position"][0] += 1
            elif kind == "summary":
                report["summary"][0]["successes"] += 1
            else:
                report["runs"][0]["checkpoint_sha256"] = "different-policy"
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))

    def test_missing_seed_condition_source_or_changed_training_contract_fail(self):
        for kind in ("seed", "grid", "protocol", "source", "imitation", "noise"):
            report = self.report()
            if kind == "seed":
                report["runs"].pop()
            elif kind == "grid":
                report["results"].pop()
            elif kind == "protocol":
                report["protocol"]["transitions_per_run"] = 16
            elif kind == "source":
                report["source_archive_sha256"] = "different-source"
            elif kind == "imitation":
                report["runs"][0]["manifest"]["demonstrations"] = True
            else:
                report["runs"][0]["manifest"]["task_signature"]["task"]["action_noise"] = 0.9
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))


if __name__ == "__main__":
    unittest.main()
