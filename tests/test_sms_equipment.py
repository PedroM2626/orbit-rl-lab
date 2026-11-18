"""Equipment comes from Mario and stage/save rules, not scenery heuristics."""

from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import import_sunshine as sms
from sms_equipment import apply_visits, mario_flags, stage_archives


class Equipment(unittest.TestCase):
    def test_mario_flag_overrides_scenery_with_and_without_a_light_map(self):
        mario = {"rest": struct.pack(">3I", 0, 100, 0)}
        self.assertTrue(mario_flags(mario)["has_fludd"])
        self.assertIsNotNone(sms.fludd_for({"Mario": [mario]})[0])
        mario["rest"] = (
            struct.pack(">2I", 1, 7) + b"\x00\x04lamp" + struct.pack(">2I", 100, 1)
        )
        self.assertFalse(mario_flags(mario)["has_fludd"])
        self.assertIsNone(sms.fludd_for({"Mario": [mario], "NozzleBox": [{}]})[0])
        with self.assertRaises(ValueError):
            mario_flags({"rest": struct.pack(">2I", 1, 7)})

    def test_primary_shine_flag_controls_theft_return_visits_and_the_red_switch(self):
        doc = {
            "variants": [
                {"id": "main", "name": "Main Shine", "goal_star": "shine"},
                {"id": "red_coins", "name": "Red coins", "goal_star": "red"},
            ],
            "collectibles": [
                {"id": "shine", "variants": ["main"]},
                {"id": "red", "variants": ["red_coins"]},
            ],
            "fludd": {"nozzle": "hover"},
            "switches": [{"id": "button", "source": {"class": "RedCoinSwitch"}}],
        }
        apply_visits(doc, {"has_fludd": True}, [{"stage": 31, "theft_shine_id": 55}])
        self.assertEqual(doc["fludd"]["variants"], ["main_revisit", "red_coins"])
        self.assertEqual(doc["switches"][0]["variants"], doc["fludd"]["variants"])
        self.assertEqual(doc["collectibles"][0]["variants"], ["main", "main_revisit"])
        self.assertFalse(doc["variants"][0]["source_visit"]["primary_shine_obtained"])
        self.assertTrue(doc["variants"][-1]["source_visit"]["primary_shine_obtained"])

    def test_stage_number_follows_nested_archive_order_and_counts_are_checked(self):
        def node(kind, payload):
            k = kind.encode()
            body = struct.pack(">HH", 0, len(k)) + k + b"\x00\x00\x00\x01x" + payload
            return struct.pack(">I", len(body) + 4) + body

        tables = []
        for stage in range(32):
            child = (
                node("ScenarioArchiveName", b"\x00\x0ctest_ex0.arc")
                if stage == 31
                else b""
            )
            tables.append(
                node(
                    "ScenarioArchiveNameTable",
                    struct.pack(">I", int(bool(child))) + child,
                )
            )
        payload = struct.pack(">I", 32) + b"".join(tables)
        root = node("ScenarioArchiveNamesInStage", payload)
        contexts = stage_archives(root, sms.scan_nodes)
        self.assertEqual(contexts["test_ex0"][0]["stage"], 31)
        self.assertEqual(contexts["test_ex0"][0]["theft_shine_id"], 55)
        with self.assertRaises(ValueError):
            stage_archives(
                node(
                    "ScenarioArchiveNamesInStage",
                    struct.pack(">I", 31) + b"".join(tables),
                ),
                sms.scan_nodes,
            )


if __name__ == "__main__":
    unittest.main()
