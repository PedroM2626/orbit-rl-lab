import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from collapse_evidence import evidence_errors


class CollapseEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/collapse_shrink_20261124.json").read_text())

    def test_measured_record_passes_and_altered_scale_or_render_claims_fail(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/luigis_purple_coins_original.json")
        self.assertEqual(evidence_errors(ROOT, self.report()), [])
        for kind in ("scale", "render"):
            broken = self.report()
            row = next(r for r in broken["probe"]["results"] if r["case"] == "centre")
            if kind == "scale":
                row["after"]["samples"][1]["scale"] = [1, 1, 1]
            else:
                row["after"]["samples"][1]["render_mean_absolute_error"] = 4
            self.assertTrue(evidence_errors(ROOT, broken))

    def test_missing_phase_native_or_source_fingerprints_cannot_pass(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/luigis_purple_coins_original.json")
        for kind in ("phase", "native", "source"):
            broken = self.report()
            if kind == "phase":
                broken["probe"]["results"][0]["after"]["samples"].pop()
            elif kind == "native":
                broken["native_sha256"] = "different-native"
            else:
                broken["source_archive_sha256"] = "different-source"
            self.assertTrue(evidence_errors(ROOT, broken))
