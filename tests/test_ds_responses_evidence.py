"""The DS level's measured responses are the only change to the level older proofs saw."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_responses import COURSE_RESPONSES
from ds_responses_evidence import REPORT, archived_levels, evidence_errors, level_before_responses


class DSMeasuredResponsesEvidence(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT / REPORT).read_text(encoding="utf8"))

    def test_the_level_differs_from_the_one_older_proofs_saw_by_the_responses_only(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        self.assertEqual(evidence_errors(ROOT, self.report), [])
        before, after = archived_levels(ROOT)
        self.assertEqual(level_before_responses(ROOT, after), before)
        self.assertEqual(level_before_responses(ROOT, before), before)
        self.assertEqual(set(after["player_physics"]) - set(before["player_physics"]), set(COURSE_RESPONSES))

    def test_the_figures_in_the_level_are_the_ones_in_the_tool(self):
        _, after = archived_levels(ROOT)
        for key, value in COURSE_RESPONSES.items():
            self.assertEqual(after["player_physics"][key], value, key)

    def test_a_changed_level_or_scope_is_refused(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        bad = copy.deepcopy(self.report)
        bad["original_game_equivalence"] = True
        self.assertTrue(evidence_errors(ROOT, bad))
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder)
            import ds_fixed_clock_evidence, ds_pound_evidence, ds_random_clock_evidence
            later = []
            for step in (ds_random_clock_evidence, ds_fixed_clock_evidence, ds_pound_evidence):
                report = json.loads((ROOT / step.REPORT).read_text(encoding="utf8"))
                later += [step.REPORT, report["source_archive"]]
            for name in ("levels/ttc_ds_original.json", REPORT, self.report["source_archive"], *later):
                destination = fixture / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = (ROOT / name).read_bytes()
                destination.write_bytes(data.replace(b"\r\n", b"\n") if name.endswith(".json") else data)
            self.assertEqual(evidence_errors(fixture, self.report), [])
            path = fixture / "levels/ttc_ds_original.json"
            changed = json.loads(path.read_text(encoding="utf8"))
            changed["player_physics"]["discrete_gravity"]["released_rising"] = 3
            path.write_text(json.dumps(changed), encoding="utf8")
            self.assertTrue(evidence_errors(fixture, self.report))


if __name__ == "__main__":
    unittest.main()
