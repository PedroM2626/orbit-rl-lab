import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from native_ds_evidence import evidence_errors


class NativeDsEvidence(unittest.TestCase):
    def test_finite_grid_rejects_deleted_samples_changed_rates_and_isolation_claims(self):
        measured = json.loads((ROOT / "benchmarks/native_ds_build_20261124.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("grid", "rate", "scope", "build"):
            report = copy.deepcopy(measured)
            if kind == "grid":
                report["measurements"].pop()
            elif kind == "rate":
                report["summary"][0]["median_transitions_per_second"] *= 100
            elif kind == "scope":
                report["scope"]["hardware_isolated"] = True
            else:
                report["cli_sha256"] = "unmeasured-build"
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))
