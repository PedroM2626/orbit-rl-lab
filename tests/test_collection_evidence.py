"""A collection proof cannot silently become a partial pickup or a Shine proof."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from verify_collections import collection_targets, evidence_errors, semantic_hash, verify


class CollectionEvidence(unittest.TestCase):
    def document(self):
        return {"variants": [{"id": "collect"}, {"id": "main", "goal_star": "star"}], "collectibles": [
            {"id": "red", "kind": "red_coin"},
            {"id": "blue", "kind": "blue_coin", "variants": ["collect"]},
            {"id": "inactive", "kind": "coin", "variants": ["main"]},
            {"id": "life", "kind": "one_up"},
            {"id": "star", "kind": "star"},
        ]}

    def fixture(self, root):
        level = self.document()
        sequence = {"level": "level.json", "variant": "collect", "steps": 10}
        (root / "level.json").write_text(json.dumps(level))
        (root / "sequence.json").write_text(json.dumps(sequence))
        return {"level": "level.json", "sequence": "sequence.json", "variant": "collect",
                "level_semantic_sha256": semantic_hash(level),
                "sequence_semantic_sha256": semantic_hash(sequence),
                "required_coins": ["blue", "red"], "episodes": 8, "accepted_episodes": 8,
                "results": [{"seed": seed, "collected": ["blue", "red"], "steps": 10,
                             "health": 8, "deaths": 0, "success": False,
                             "terminated": False, "truncated": False} for seed in range(8)]}

    def test_targets_include_every_active_coin_and_exclude_optional_items(self):
        self.assertEqual(collection_targets(self.document(), "collect"), ["blue", "red"])
        for variant in ("main", "absent"):
            with self.assertRaises(ValueError):
                collection_targets(self.document(), variant)
        with self.assertRaisesRegex(ValueError, "at least one"):
            collection_targets({"collectibles": []}, "")

    def test_partial_dead_terminal_and_duplicate_seed_reports_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            self.assertEqual(evidence_errors(root, row), [])
            for key, value in (("collected", ["red"]), ("health", 0), ("deaths", 1),
                               ("success", True), ("terminated", True), ("truncated", True),
                               ("steps", 9), ("seed", 1)):
                with self.subTest(key=key):
                    broken = copy.deepcopy(row)
                    broken["results"][0][key] = value
                    self.assertTrue(evidence_errors(root, broken))
            row["required_coins"] = ["red"]
            self.assertTrue(evidence_errors(root, row))

    def test_stale_coin_or_sequence_fingerprints_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.fixture(root)
            for key in ("level", "sequence"):
                broken = copy.deepcopy(row)
                broken[key + "_semantic_sha256"] = "outdated"
                self.assertTrue(evidence_errors(root, broken))

    def test_empty_recordings_and_terminal_missions_are_rejected_before_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            level = root / "level.json"
            level.write_text(json.dumps(self.document()))
            sequence = root / "sequence.json"
            sequence.write_text(json.dumps({"level": str(level), "variant": "main", "steps": 1, "hold": 1, "controls": [[0] * 5]}))
            with self.assertRaisesRegex(ValueError, "without a goal"):
                verify(sequence)
            sequence.write_text(json.dumps({"level": str(level), "variant": "collect", "steps": 2, "hold": 1, "controls": [[0] * 5]}))
            with self.assertRaisesRegex(ValueError, "Saved steps"):
                verify(sequence)
            sequence.write_text(json.dumps({"level": str(level), "variant": "collect", "steps": 0, "hold": 1, "controls": []}))
            with self.assertRaises(ValueError):
                verify(sequence)

    def test_original_nonterminal_scene_collects_both_coins_from_spawn(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/sms_dolpic_ex3_original.json")
        from mario_rl.env import _find_library
        try:
            library = _find_library(None)
        except FileNotFoundError:
            self.skipTest("Build the native library")
        row = verify(ROOT / "examples/sequences/sunshine_dolpic_ex3_collect.json", library=library)
        self.assertEqual(row["accepted_episodes"], 8)
        self.assertEqual(row["required_coins"], ["coinred_4730", "coinred_4826"])
        self.assertTrue(all(not result["success"] for result in row["results"]))
        self.assertEqual(evidence_errors(ROOT, row), [])


if __name__ == "__main__":
    unittest.main()
