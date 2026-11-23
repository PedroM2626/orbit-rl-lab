import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from electric_rail_evidence import evidence_errors


class ElectricRailEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/electric_rail_gravity_20261123.json").read_text())

    def test_saved_evidence_passes_but_changed_damage_or_source_fails(self):
        report = self.report()
        self.assertEqual(evidence_errors(ROOT, report), [])
        broken = copy.deepcopy(report)
        broken["source_archive_sha256"] = "different-source"
        self.assertTrue(evidence_errors(ROOT, broken))
        broken = copy.deepcopy(report)
        next(r for r in broken["native_probe"]["results"] if r["case"] == "fixed_posts_after_switch")["after"]["after_controls"]["health"] = 8
        self.assertTrue(evidence_errors(ROOT, broken))

    def test_missing_case_changed_native_or_incomplete_replays_fail(self):
        for kind in ("case", "native", "replays", "import"):
            broken = self.report()
            if kind == "case":
                broken["native_probe"]["results"].pop()
            elif kind == "native":
                broken["native_sha256"] = "different-native"
            elif kind == "replays":
                broken["canonical_replays"]["accepted_episodes"] = 239
            else:
                broken["owned_reimports"]["scenes"][0]["old_and_new_imports_identical"] = False
            self.assertTrue(evidence_errors(ROOT, broken))
