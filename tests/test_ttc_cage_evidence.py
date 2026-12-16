import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ttc_cage_evidence import evidence_errors, star5_errors, star2_errors


class CageEvidence(unittest.TestCase):
    def test_star2_proofs_preserve_activation_and_reference_lifetime_limit(self):
        measured = json.loads((ROOT / "benchmarks/ttc_ds_star2_clocks_20261124.json").read_text())
        self.assertEqual(star2_errors(ROOT, measured), [])
        for kind in ("lifetime", "switch", "timing", "position"):
            report = copy.deepcopy(measured)
            if kind == "lifetime":
                report["lifetime_steps_configured"] = True
            elif kind == "switch":
                report["accepted"][0]["searched_terminal"]["activated_switches"] = []
            elif kind == "timing":
                report["accepted"][0]["controls_after_switch"] += 1
            else:
                report["accepted"][0]["replay"]["results"][0]["position"][0] += 1
            with self.subTest(kind=kind):
                self.assertTrue(star2_errors(ROOT, report))

    def test_star5_all_clock_proofs_pass_and_false_coverage_or_success_fails(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        measured = json.loads((ROOT / "benchmarks/ttc_ds_star5_clocks_20261124.json").read_text())
        self.assertEqual(star5_errors(ROOT, measured), [])
        for kind in ("coverage", "success", "steps", "source"):
            report = copy.deepcopy(measured)
            if kind == "coverage":
                report["accepted"].pop()
            elif kind == "success":
                report["accepted"][0]["searched_terminal"]["success"] = False
            elif kind == "steps":
                report["accepted"][0]["replay"]["results"][0]["steps"] += 1
            else:
                report["source_archive_sha256"] = "different-source"
            with self.subTest(kind=kind):
                self.assertTrue(star5_errors(ROOT, report))

    def test_native_proofs_pass_and_filtered_failures_or_false_replays_fail(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        measured = json.loads((ROOT / "benchmarks/ttc_ds_cage_clocks_20261124.json").read_text())
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("phase", "suffix", "replay", "source"):
            report = copy.deepcopy(measured)
            if kind == "phase":
                report["phase_search"]["results"].pop()
            elif kind == "suffix":
                report["suffix_search"]["results"].pop()
            elif kind == "replay":
                report["accepted"][0]["independent_replay"]["successes"] = 7
            else:
                report["source_archive_sha256"] = "different-source"
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))
