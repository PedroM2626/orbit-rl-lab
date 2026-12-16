import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_star4_evidence import DS_THWOMP_REPORTS, evidence_errors


class DsStar4Evidence(unittest.TestCase):
    def test_separate_seed_proofs_reject_missing_seeds_relaxed_caps_and_policy_claims(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        for name in DS_THWOMP_REPORTS:
            measured = json.loads((ROOT / name).read_text(encoding="utf-8"))
            self.assertEqual(evidence_errors(ROOT, measured), [])
            for kind in ("seed", "cap", "policy", "failed_probe", "phase"):
                report = copy.deepcopy(measured)
                if kind == "seed":
                    report["results"].pop()
                elif kind == "cap":
                    report["canonical_max_steps"] = 12000
                elif kind == "policy":
                    report["single_robust_policy"] = True
                elif kind == "phase":
                    if report.get("clock") == "slow":
                        report["phase_wait_probe"]["first_accepted_wait_controls"] = 0
                    elif report.get("clock") == "stopped":
                        report["phase_alignment"]["wait_controls_by_seed"][2] = 0
                    else:
                        report["idle_cut_probe"]["successes"] = 1
                else:
                    report["single_input_probe"]["successes"] = 8
                with self.subTest(report=name, kind=kind):
                    self.assertTrue(evidence_errors(ROOT, report))
