"""The source fixed clocks and the ground pound are the only changes to the DS level older proofs saw."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ds_fixed_clock_evidence as fixed
import ds_pound_evidence as pound
from ds_responses import GROUND_POUND_RESPONSE


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


class DSLaterStepsEvidence(unittest.TestCase):
    def test_the_ground_pound_step_adds_only_the_measured_pound(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        report = read(pound.REPORT)
        self.assertEqual(pound.evidence_errors(ROOT, report), [])
        before, after = pound.archived_levels(ROOT)
        self.assertEqual(after["player_physics"]["ground_pound_response"], GROUND_POUND_RESPONSE)
        self.assertEqual(pound.level_before_ground_pound(ROOT, after), before)
        self.assertEqual(pound.level_before_ground_pound(ROOT, before), before)

    def test_the_fixed_clock_step_changes_only_slow_and_fast_state_machines(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        report = read(fixed.REPORT)
        self.assertEqual(fixed.evidence_errors(ROOT, report), [])
        before, after = fixed.archived_levels(ROOT)
        self.assertEqual(fixed.level_before_fixed_clocks(ROOT, after), before)
        changed = fixed.changed_meshes(before, after)
        self.assertEqual(len(changed), report["changed_meshes"])
        self.assertTrue(changed)

    def test_overstated_scope_or_another_count_is_refused(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        for step in (fixed, pound):
            bad = copy.deepcopy(read(step.REPORT))
            bad["original_game_equivalence"] = True
            self.assertTrue(step.evidence_errors(ROOT, bad))
        bad = copy.deepcopy(read(fixed.REPORT))
        bad["changed_meshes"] += 1
        self.assertTrue(fixed.evidence_errors(ROOT, bad))

    def test_only_a_slow_or_fast_route_can_replace_an_archived_one(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        old = {"controls": [[0]], "variant": "star_2_slow", "character": "luigi"}
        new = {**old, "controls": [[1]]}
        self.assertTrue(fixed.replaced_route(ROOT, "slow", old, new))
        self.assertFalse(fixed.replaced_route(ROOT, "stopped", old, new))
        self.assertTrue(fixed.replaced_route(ROOT, "stopped", old, {**new, "provenance": {"rerouted": {}}}))
        self.assertFalse(fixed.replaced_route(ROOT, "slow", old, old))
        self.assertFalse(fixed.replaced_route(ROOT, "slow", old, {**new, "variant": "star_2_fast"}))


if __name__ == "__main__":
    unittest.main()
