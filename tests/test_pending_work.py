"""Keep pending objectives distinct from inspection, aliases and stale evidence."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_docs import semantic_hash
from pending_work import evidence_index, level_scope
from verify_inspections import evidence_errors as inspection_errors


class PendingWork(unittest.TestCase):
    def test_inspection_evidence_checks_collision_and_preserves_nonterminal_scope(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / "levels/tick_tock_clock_original.json").is_file():
            self.skipTest("levels/tick_tock_clock_original.json is not generated")
        report = json.loads((root / "benchmarks/nonterminal_inspections.json").read_bytes())
        self.assertEqual(inspection_errors(root, report), [])
        stopped = next(row for row in report["results"] if row["variant"] == "static_stopped")
        stopped["seeds"][0]["changed_poses"] = 1
        self.assertTrue(inspection_errors(root, report))
        stopped["seeds"][0]["changed_poses"] = 0
        stopped["seeds"][0]["success"] = True
        self.assertTrue(inspection_errors(root, report))

    def test_inspection_collection_and_bowser_do_not_inflate_objectives(self):
        self.assertEqual(
            level_scope("tick_tock_clock_original.json", {"id": "static_slow"}),
            "inspection_without_terminal_goal",
        )
        self.assertEqual(
            level_scope("sms_mam_ex1_original.json", {"id": "collect"}),
            "collection_without_terminal_goal",
        )
        self.assertEqual(
            level_scope(
                "center_of_the_universe_original.json",
                {"id": "scenario_1", "goal_star": "grandstar"},
            ),
            "original_bowser_fight_outside_scope",
        )
        self.assertEqual(
            level_scope(
                "ttc_ds_original.json", {"id": "star_1_stopped", "goal_star": "star"}
            ),
            "requested_terminal_objective",
        )

        self.assertEqual(
            level_scope("ttc_ds_original.json", {"id": "star_1_stopped"}),
            "requested_terminal_objective",
        )

    def fixture(self, root):
        sequence = {"level": "level.json", "variant": "main", "steps": 2}
        for name in ("sequence", "level"):
            (root / f"{name}.json").write_text(
                json.dumps(sequence if name == "sequence" else {}), encoding="utf8"
            )
        row = {
            "sequence": "sequence.json",
            "level": "level.json",
            "variant": "main",
            "sequence_semantic_sha256": semantic_hash(sequence),
            "level_semantic_sha256": semantic_hash({}),
            "episodes": 1,
            "successes": 1,
            "expected_steps_match": True,
            "native_sha256": "recorded-build",
            "results": [{"seed": 0, "success": True, "steps": 2}],
        }
        return row

    def test_multiple_seed_plans_still_refer_to_one_objective(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            other = {**row, "results": [{"seed": 1, "success": True, "steps": 2}]}
            (root / "report.json").write_text(
                json.dumps({"full_start": True, "results": [row, other]}),
                encoding="utf8",
            )
            index, errors, _ = evidence_index(
                root, [("report.json", "separate_seed_plan")]
            )
            self.assertEqual(errors, [])
            self.assertEqual(len(index), 1)
            self.assertEqual(
                [e["kind"] for e in index[("level.json", "main")]],
                ["separate_seed_plan"] * 2,
            )

    def test_stale_or_non_full_start_evidence_does_not_close_an_objective(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            (root / "report.json").write_text(
                json.dumps({"full_start": False, "results": [row]}), encoding="utf8"
            )
            index, errors, _ = evidence_index(
                root, [("report.json", "fixed_recording")]
            )
            self.assertFalse(index)
            self.assertTrue(errors)
            (root / "report.json").write_text(
                json.dumps({"full_start": True, "results": [row]}), encoding="utf8"
            )
            (root / "level.json").write_text('{"changed": true}', encoding="utf8")
            index, errors, _ = evidence_index(
                root, [("report.json", "fixed_recording")]
            )
            self.assertFalse(index)
            self.assertTrue(any("Stale" in e for e in errors))

    def test_declared_seed_cohort_must_be_complete_before_closing_an_objective(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            report = {"full_start": True, "required_seeds": [0, 1], "results": [row]}
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf8")
            index, errors, _ = evidence_index(root, [("report.json", "separate_seed_plan")])
            self.assertFalse(index)
            self.assertTrue(any("seed coverage" in error for error in errors))
            report["results"].append({**row, "results": [{"seed": 1, "success": True, "steps": 2}]})
            path.write_text(json.dumps(report), encoding="utf8")
            index, errors, _ = evidence_index(root, [("report.json", "separate_seed_plan")])
            self.assertEqual(errors, [])
            self.assertEqual(len(index), 1)

    def test_renaming_a_report_variant_cannot_verify_another_mission(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            row["variant"] = "another_mission"
            (root / "report.json").write_text(
                json.dumps({"full_start": True, "results": [row]}), encoding="utf8"
            )
            index, errors, _ = evidence_index(
                root, [("report.json", "fixed_recording")]
            )
            self.assertFalse(index)
            self.assertTrue(any("metadata" in e for e in errors))
            row["variant"] = "main"
            (root / "report.json").write_text(
                json.dumps({"full_start": True, "results": [row]}), encoding="utf8"
            )
            index, errors, _ = evidence_index(
                root, [("report.json", "fixed_recording")]
            )
            self.assertFalse(index)
            self.assertTrue(any("eight" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
