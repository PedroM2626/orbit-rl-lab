"""Slide importer tests on a synthetic decompilation checkout (no game data)."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import import_sm64_slides as slides

COLLISION = """
const Collision pss_seg7_collision[] = {
    COL_INIT(),
    COL_VERTEX_INIT(4),
    COL_VERTEX(0, 0, 0),
    COL_VERTEX(1000, 0, 0),
    COL_VERTEX(0, -200, 2000),
    COL_VERTEX(1000, -200, 2000),
    COL_TRI_INIT(SURFACE_DEFAULT, 1),
    COL_TRI(0, 2, 1),
    COL_TRI_INIT(SURFACE_TIMER_END, 1),
    COL_TRI(1, 2, 3),
    COL_TRI_STOP(),
    COL_END()
};
"""
SCRIPT = """
const LevelScript level_pss_entry[] = {
    AREA(/*index*/ 1, pss_geo),
        OBJECT(/*model*/ MODEL_NONE, /*pos*/ 100, 500, 100, /*angle*/ 0, 90, 0, /*bhvParam*/ 0, /*bhv*/ bhvAirborneWarp),
        TERRAIN(/*terrainData*/ pss_seg7_collision),
    END_AREA(),
};
"""
MACRO = """
const MacroObject pss_seg7_macro_objs[] = {
    MACRO_OBJECT(/*preset*/ macro_yellow_coin_1, /*yaw*/ 0, /*pos*/ 200, -10, 300),
    MACRO_OBJECT(/*preset*/ macro_coin_line_horizontal, /*yaw*/ 90, /*pos*/ 500, 0, 500),
    MACRO_OBJECT(/*preset*/ macro_1up, /*yaw*/ 0, /*pos*/ 0, 0, 0),
    MACRO_OBJECT_END(),
};
"""


def checkout(root):
    area = root / "levels" / "pss" / "areas" / "1"
    area.mkdir(parents=True)
    (area / "collision.inc.c").write_text(COLLISION)
    (area / "macro.inc.c").write_text(MACRO)
    (root / "levels" / "pss" / "script.c").write_text(SCRIPT)


SPEC = {"id": "pss_test", "name": "Test slide", "level": "pss", "areas": [1], "finish": {"surface": "SURFACE_TIMER_END"}, "max_steps": 600}


class SlideTests(unittest.TestCase):
    def test_areas_are_stitched_by_subtracting_the_instant_warp_displacements(self):
        spec = {"areas": [2, 3, 4], "displacements": {3: (10, 20, 30), 4: (1, 2, 3)}}
        self.assertEqual(slides.area_offsets(spec), {2: [0, 0, 0], 3: [-10, -20, -30], 4: [-11, -22, -33]})

    def test_level_has_slide_terrain_coins_a_finish_star_and_the_warp_spawn(self):
        with tempfile.TemporaryDirectory() as folder:
            checkout(Path(folder))
            level = slides.build_slide(SPEC, folder)
        self.assertEqual(level["terrain"], "slide")
        coins = [c for c in level["collectibles"] if c["kind"] == "coin"]
        self.assertEqual(len(coins), 1 + 5)  # one coin plus a five-coin line; the 1-up is skipped
        self.assertEqual(level["spawn"]["position"], [1.0, 5.0, 1.0])
        self.assertAlmostEqual(level["spawn"]["yaw"], math.pi / 2)
        finish = level["collectibles"][-1]
        self.assertEqual((finish["id"], finish["kind"]), ("slide_finish", "star"))
        self.assertEqual(level["variants"][0]["goal_star"], "slide_finish")
        # the finish is the centroid of the TIMER_END triangle, lifted 0.9 m
        self.assertAlmostEqual(finish["position"][0], (10 + 0 + 10) / 3, places=5)
        self.assertAlmostEqual(finish["position"][1], -2 * 2 / 3 + 0.9 - 0 + 0, places=1)
        skipped = [r for r in level["metadata"]["import_report"]["unsupported_records"] if "macro_1up" in r.get("reason", "")]
        self.assertTrue(skipped)

    def test_coin_lines_follow_the_yaw_and_snap_to_the_floor(self):
        with tempfile.TemporaryDirectory() as folder:
            checkout(Path(folder))
            level = slides.build_slide(SPEC, folder)
        line = [c for c in level["collectibles"] if c["source"].get("preset") == slides.COIN_LINE]
        self.assertEqual(len(line), 5)
        xs = sorted(round(c["position"][0], 3) for c in line)
        self.assertEqual(xs, [1.8, 3.4, 5.0, 6.6, 8.2])  # yaw 90 deg runs along +X in 160 unit steps
        self.assertTrue(all(abs(c["position"][2] - 5.0) < 1e-6 for c in line))


if __name__ == "__main__":
    unittest.main()
