import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_star4_evidence import evidence_errors


class DsStar4Evidence(unittest.TestCase):
    def test_separate_seed_proofs_reject_missing_seeds_relaxed_caps_and_policy_claims(self):
        measured = json.loads((ROOT / "benchmarks/ttc_ds_thwomp_seed_plans_20261125.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("seed", "cap", "policy", "failed_probe"):
            report = copy.deepcopy(measured)
            if kind == "seed":
                report["results"].pop()
            elif kind == "cap":
                report["canonical_max_steps"] = 12000
            elif kind == "policy":
                report["single_robust_policy"] = True
            else:
                report["single_input_probe"]["successes"] = 8
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))
