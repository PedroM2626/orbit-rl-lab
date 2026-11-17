"""Generic course-object layer: water boxes, behavior tables and (with the checkout present) real courses."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import import_sm64 as static  # noqa: E402
import import_sm64_courses as courses  # noqa: E402
import import_sm64_objects as objects  # noqa: E402

SOURCE = ROOT / "local_assets" / "sm64_source"


class HelperTests(unittest.TestCase):
    def test_water_boxes_become_bodies_and_haze_is_skipped(self):
        text = ("COL_WATER_BOX_INIT(3),\nCOL_WATER_BOX(0, -1000, -2000, 3000, 4000, 500),\n"
                "COL_WATER_BOX(1, 0, 0, 100, 100, -200),\nCOL_WATER_BOX(50, 0, 0, 100, 100, 0),\n")
        water, skipped = objects.water_boxes(text, 0.01, floor_y=-30.0)
        self.assertEqual(len(water), 2)
        self.assertEqual(water[0]["vertices"][0], [-10.0, 5.0, -20.0])
        self.assertEqual(water[0]["vertices"][2], [30.0, 5.0, 40.0])
        self.assertAlmostEqual(water[0]["depth"], 35.0)
        self.assertEqual(water[1]["depth"], 28.0)  # surface at -2 m over a floor at -30 m
        self.assertEqual([item["id"] for item in skipped], [50])

    def test_behavior_tables_keep_order_and_nulls(self):
        with tempfile.TemporaryDirectory() as folder:
            behaviors = Path(folder) / "src" / "game" / "behaviors"
            behaviors.mkdir(parents=True)
            (behaviors / "t.inc.c").write_text("static Collision const *sTable[] = {\n a_collision, // first\n NULL,\n /* x */ b_collision,\n};\n")
            self.assertEqual(objects.behavior_table(Path(folder), "t.inc.c", "sTable"), ["a_collision", None, "b_collision"])
            with self.assertRaises(static.ImportFailure):
                objects.behavior_table(Path(folder), "t.inc.c", "sMissing")

    def test_force_parameter_is_kept_for_wind_and_moving_sand_only(self):
        text = ("COL_INIT(),\nCOL_VERTEX_INIT(3),\nCOL_VERTEX(0,0,0),\nCOL_VERTEX(1,0,0),\nCOL_VERTEX(0,0,1),\n"
                "COL_TRI_INIT(SURFACE_HORIZONTAL_WIND, 1),\nCOL_TRI_SPECIAL(0, 1, 2, 0x2B),\nCOL_TRI_STOP(),\n"
                "COL_TRI_INIT(SURFACE_SHALLOW_MOVING_QUICKSAND, 1),\nCOL_TRI_SPECIAL(0, 2, 1, 0x100),\nCOL_TRI_STOP(),\n"
                "COL_TRI_INIT(SURFACE_BURNING, 1),\nCOL_TRI_SPECIAL(0, 1, 2, 0x0),\nCOL_TRI_STOP(),\nCOL_END(),\n")
        meshes, unsupported = static.parse_collision(text, 1.0)
        self.assertEqual(meshes[0]["surfaces"], ["SURFACE_HORIZONTAL_WIND@43", "SURFACE_SHALLOW_MOVING_QUICKSAND@256", "SURFACE_BURNING"])
        self.assertEqual(len(unsupported), 1)  # only the burning triangle's parameter is not simulated


@unittest.skipUnless((SOURCE / "levels" / "hmc" / "areas" / "1" / "collision.inc.c").exists() and (SOURCE / "src/game/behaviors/seesaw_platform.inc.c").exists(),
                     "the decompilation checkout is not present")
class CourseTests(unittest.TestCase):
    def test_hazy_maze_cave_gets_water_poles_flames_hearts_and_enemies(self):
        document = courses.import_course(SOURCE, "hmc")
        stats = document["metadata"]["import_report"]["generic_objects"]
        self.assertEqual((stats["water"], stats["poles"], stats["flames"], stats["hearts"]), (1, 2, 2, 1))
        self.assertGreater(stats["enemies"], 10)
        self.assertEqual(len(document["water"]), 1)
        # the toxic haze boxes are reported, not turned into water
        reasons = [e.get("reason", "") for e in document["metadata"]["import_report"]["unsupported_records"]]
        self.assertTrue(any("toxic haze" in r for r in reasons))

    def test_bowser_in_the_fire_sea_gets_moving_platforms_and_one_ups(self):
        document = courses.import_course(SOURCE, "bitfs")
        moving = [m for m in document["meshes"] if m.get("motion")]
        self.assertGreaterEqual(len(moving), 4)
        self.assertTrue(any(c["kind"] == "one_up" for c in document["collectibles"]))
        kinds = {m["motion"]["kind"] for m in moving}
        self.assertTrue(kinds & {"ping_pong", "rotate", "seesaw"})


if __name__ == "__main__":
    unittest.main()
