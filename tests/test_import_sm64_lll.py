"""Lethal Lava Land volcano importer: the committed level against a fresh import, when the checkout is present."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import import_sm64_lll as lll  # noqa: E402
from benchmark_libraries import with_responses  # noqa: E402

SOURCE = ROOT / "local_assets" / "sm64_source"
LEVEL = ROOT / "levels" / "sm64_lll_volcano_original.json"


class CommittedLevelTests(unittest.TestCase):
    def setUp(self):
        from retail_guard import require_local_asset

        require_local_asset(LEVEL)
        self.level = json.loads(LEVEL.read_text(encoding="utf-8"))

    def test_the_two_acts_and_the_lava_are_set_up(self):
        goals = {v["id"]: v.get("goal_star") for v in self.level["variants"]}
        self.assertEqual(goals, {"static": None, "star_05": "script_collectible_000", "star_06": "script_collectible_001"})
        stars = {c["id"]: c["position"] for c in self.level["collectibles"] if c["kind"] == "star"}
        self.assertEqual(stars["script_collectible_000"], [25.23, 38.5, -9.01])
        self.assertEqual(stars["script_collectible_001"], [18.0, 34.0, 14.5])
        self.assertTrue(self.level["player_physics"]["n64_lava_boost"])

    def test_the_actors_of_the_volcano(self):
        actors = [m["motion"]["sm64"]["actor"] for m in self.level["meshes"] if m.get("motion")]
        self.assertEqual(sorted(actors), ["falling_wall", "near_spin", "track", "track"])
        kinds = sorted(h["kind"] for h in self.level["hazards"])
        self.assertEqual(kinds, ["fire_bar", "flame_jet", "flame_jet", "flame_jet"])
        self.assertEqual(len(self.level["poles"]), 6)

    def test_benchmark_response_modes_keep_lava_boost_and_walking_compatible(self):
        plain = with_responses(self.level, False)["player_physics"]
        self.assertFalse(plain.get("n64_lava_boost"))
        self.assertFalse(plain.get("n64_walking"))
        enabled = with_responses(self.level, True)["player_physics"]
        self.assertTrue(enabled["n64_lava_boost"])
        self.assertTrue(enabled["n64_walking"])


class FreshImportTests(unittest.TestCase):
    @unittest.skipUnless(SOURCE.joinpath("levels", "lll", "script.c").is_file(), "the decompilation checkout is not present")
    def test_committed_level_matches_a_fresh_import(self):
        fresh = json.loads(json.dumps(lll.import_lll_volcano(SOURCE)))
        saved = json.loads(LEVEL.read_text(encoding="utf-8"))
        for document in (fresh, saved):
            document["provenance"].pop("source_commit", None)
        self.assertEqual(fresh, saved)

    @unittest.skipUnless(SOURCE.joinpath("levels", "lll", "script.c").is_file(), "the decompilation checkout is not present")
    def test_optional_enemies_import_bullies_and_bouncing_fireballs(self):
        with_enemies = lll.import_lll_volcano(SOURCE, enemies=True)
        kinds = sorted(e["kind"] for e in with_enemies.get("enemies", []))
        self.assertEqual(
            kinds,
            ["sm64_bouncing_fireball", "sm64_bouncing_fireball", "sm64_bully", "sm64_bully"],
        )
        unsupported = {r.get("behavior") for r in with_enemies["metadata"]["import_report"]["unsupported_records"]}
        self.assertNotIn("macro_small_bully", unsupported)
        self.assertNotIn("macro_bouncing_fireball_2", unsupported)


if __name__ == "__main__":
    unittest.main()
