import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from tutorial_evidence import tutorial_errors, goal_contract_errors, seed_extension_errors


class TutorialEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/tutorial_pure_rl_20261123.json").read_text())

    def test_measured_report_passes_and_false_success_or_clean_counts_fail(self):
        report = self.report()
        self.assertEqual(tutorial_errors(ROOT, report), [])
        for field, value in (("successes", 0), ("clean_successes", 0), ("episodes", 15)):
            broken = copy.deepcopy(report)
            broken["original_level_evaluation"]["results"][0][field] = value
            self.assertTrue(tutorial_errors(ROOT, broken))
        broken = copy.deepcopy(report)
        broken["original_level_evaluation"]["results"][0]["results"][0]["stars"] = 0
        self.assertTrue(tutorial_errors(ROOT, broken))

    def test_missing_cells_changed_checkpoints_and_demonstration_claims_fail(self):
        for kind in ("grid", "checkpoint", "source", "demonstrations"):
            broken = self.report()
            if kind == "grid":
                broken["original_level_evaluation"]["results"].pop()
            elif kind == "checkpoint":
                broken["results"][0]["checkpoint_sha256"] = "wrong-checkpoint"
            elif kind == "source":
                broken["source_archive_sha256"] = "wrong-archive"
            else:
                broken["results"][0]["manifest"]["demonstrations"] = True
            self.assertTrue(tutorial_errors(ROOT, broken))


class GoalContractEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/tutorial_goal_contract_20261123.json").read_text())

    def test_measured_pair_passes_and_wrong_counts_or_raw_actions_fail(self):
        report = self.report()
        self.assertEqual(goal_contract_errors(ROOT, report), [])
        for field, value in (("clean_successes", 0), ("action_sha256", "different-actions"), ("checkpoint_sha256", "different-policy")):
            broken = copy.deepcopy(report)
            broken["results"][0][field] = value
            self.assertTrue(goal_contract_errors(ROOT, broken))
        broken = self.report()
        next(row for row in broken["results"] if row["target_mode"] == "frozen_goal")["mean_steps"] = 0
        self.assertTrue(goal_contract_errors(ROOT, broken))

    def test_missing_cells_changed_goal_and_retraining_cannot_pass_as_a_pair(self):
        for kind in ("grid", "goal", "training"):
            broken = self.report()
            if kind == "grid":
                broken["results"].pop()
            elif kind == "goal":
                broken["contracts"][0]["goal_metres"] = [99, 99, 99]
            else:
                broken["training_performed"] = True
            self.assertTrue(goal_contract_errors(ROOT, broken))


class SeedExtensionEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT / "benchmarks/tutorial_training_seeds_20261123.json").read_text())

    def test_all_final_seeds_pass_and_wrong_outcomes_checkpoints_or_summary_fail(self):
        self.assertEqual(seed_extension_errors(ROOT, self.report()), [])
        for kind in ("outcome", "checkpoint", "mean", "summary"):
            broken = self.report()
            if kind == "outcome":
                broken["results"][0]["successes"] += 1
            elif kind == "checkpoint":
                broken["results"][0]["checkpoint_sha256"] = "different-policy"
            elif kind == "mean":
                broken["results"][0]["mean_steps"] += 1
            else:
                broken["combined_summary"][0]["successes"] += 1
            self.assertTrue(seed_extension_errors(ROOT, broken))

    def test_missing_seed_demonstrations_changed_protocol_and_source_fail(self):
        for kind in ("seed", "grid", "demonstrations", "protocol", "source"):
            broken = self.report()
            if kind == "seed":
                broken["runs"].pop()
            elif kind == "grid":
                broken["results"].pop()
            elif kind == "demonstrations":
                broken["runs"][0]["manifest"]["demonstrations"] = True
            elif kind == "protocol":
                broken["protocol"]["transitions_per_run"] = 1
            else:
                broken["source_archive_sha256"] = "different-source"
            self.assertTrue(seed_extension_errors(ROOT, broken))
