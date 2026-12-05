"""DS runtime mappings checked against source actor/player contracts."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from import_sm64ds import (
    apply_clps_runtime,
    build_playable_entities,
    decode_object_param,
    FormatError,
)


class DSSurfaceRules(unittest.TestCase):
    def test_death_and_lava_labels_preserve_the_original_clps_indices(self):
        mesh = {"triangles": [[0, 1, 2]] * 3, "metadata": {"clps_indices": [0, 1, 2]}}
        clps = {
            "entries": [
                {"index": i, "fields": {"surface_type": surface, "floor_class": floor}}
                for i, (surface, floor) in enumerate([(4, 0), (1, 1), (17, 7)])
            ]
        }
        floor_classes = apply_clps_runtime(mesh, clps)
        self.assertEqual(
            mesh["surfaces"],
            ["SM64DS_CLPS_0_DEATH_PLANE", "SM64DS_CLPS_1_BURNING", "SM64DS_CLPS_2_VANISH_CAP_WALL"],
        )
        self.assertEqual(mesh["metadata"]["clps_indices"], [0, 1, 2])
        self.assertEqual(floor_classes, {"SM64DS_CLPS_0_DEATH_PLANE": 0, "SM64DS_CLPS_1_BURNING": 1})
        with self.assertRaises(FormatError):
            apply_clps_runtime(mesh, {"entries": clps["entries"][:1]})

    def test_poles_use_source_height_bias_radius_and_bit_eight_for_headstand(self):
        def record(index, name, param):
            return {
                "index": index,
                "overlay_offset": 16 * index,
                "ram_address": 0x2100000 + 16 * index,
                "sha256": "test",
                "object_id": 243 if name == "BAR" else 79,
                "actor_id": 287 if name == "BAR" else 297,
                "reference": {"internal_name": name},
                "position": [100, 200, 300],
                "param": param,
                "param_fields": decode_object_param(name, param),
            }

        records = [
            record(0, "BAR", 0x155),
            record(1, "BAR", 0x2B3),
            record(2, "HEART", 0),
        ]
        parsed = {
            "object_tables": [
                {
                    "area": 0,
                    "sub_tables": [
                        {
                            "index": 0,
                            "category_name": "standard",
                            "star_filter": 0,
                            "records": records,
                        }
                    ],
                }
            ]
        }
        built = build_playable_entities(parsed, 10)
        first, second = built["poles"]
        self.assertEqual(first["height"], 7.5)
        self.assertAlmostEqual(first["radius"], 0x35555 / 4096 * 0.01)
        self.assertTrue(first["source"]["handstand"])
        self.assertFalse(second["source"]["handstand"])
        self.assertEqual(second["height"], 16.9)
        self.assertEqual(decode_object_param("BAR", 5)["height_units"], 1)
        self.assertEqual(built["hearts"][0]["kind"], "ds")
        self.assertEqual(built["hearts"][0]["position"], [1, 2.6, 3])
        self.assertEqual(built["unsupported"], [])


if __name__ == "__main__":
    unittest.main()
