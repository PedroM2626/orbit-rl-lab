"""Importer tests use newly authored synthetic C fragments, no game assets."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from import_sm64 import ImportFailure, IntegerConstants, import_level, parse_collision, resolve_conditionals, write_atomic


COLLISION = """
#define SIDE (50 * 2)
const Collision authored_fixture[] = {
 COL_INIT(),
 COL_VERTEX_INIT(4U),
 COL_VERTEX(-SIDE, 0, -SIDE),
 COL_VERTEX( SIDE, 0, -SIDE),
 COL_VERTEX( SIDE, 0,  SIDE),
 COL_VERTEX(-SIDE, 0,  SIDE),
 COL_TRI_INIT(SURFACE_DEFAULT, 1),
 COL_TRI(0, 2, 1),
 COL_TRI_INIT(SURFACE_BURNING, 1),
 COL_TRI_SPECIAL(0, 3, 2, 0x42),
 COL_TRI_STOP(),
 COL_WATER_BOX_INIT(1),
 COL_WATER_BOX(0, -50, -50, 50, 50, -10),
 COL_END(),
};
"""

SCRIPT = """
static const LevelScript authored_stars[] = {
 OBJECT_WITH_ACTS(MODEL_STAR, 0, 100, 0, 0, 0, 0, BPARAM1(0), bhvStar, ALL_ACTS),
 OBJECT(MODEL_NONE, 50, 100, 0, 0, 0, 0, BPARAM1(5), bhvHiddenRedCoinStar),
 RETURN(),
};
const LevelScript level_ttc_entry[] = {
 AREA(1, fixture_geo),
  JUMP_LINK(authored_stars),
  OBJECT(MODEL_NONE, 25, 0, 25, 0, 0, 0, 0, bhvUnknownClockMechanism),
 END_AREA(),
 AREA(2, other_geo),
  OBJECT(MODEL_STAR, 9999, 0, 0, 0, 0, 0, 0, bhvStar),
 END_AREA(),
 MARIO_POS(1, 90, 0, 0, 0),
 EXIT(),
};
"""

MACROS = """
const MacroObject authored_macro_objects[] = {
 MACRO_OBJECT(macro_yellow_coin_1, 0, -20, 65, 0),
 MACRO_OBJECT(macro_red_coin, 0, 20, 65, 0),
 MACRO_OBJECT_WITH_BHV_PARAM(macro_goomba, 90, 0, 0, 25, 0),
 MACRO_OBJECT(macro_ttc_pendulum, 90, 0, 100, 0),
 MACRO_OBJECT_END(),
};
"""


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.folder = self.root / "levels" / "ttc"
        self.area = self.folder / "areas" / "1"
        self.area.mkdir(parents=True)
        self.collision = self.area / "collision.inc.c"
        self.collision.write_text(COLLISION, encoding="utf8")
        (self.folder / "script.c").write_text(SCRIPT, encoding="utf8")
        (self.area / "macro.inc.c").write_text(MACROS, encoding="utf8")

    def tearDown(self):
        self.temporary.cleanup()

    def load_fixture(self, **extra):
        return import_level(collision=self.collision, source=self.root, level="ttc", area=1,
                            script=self.folder / "script.c", macro=self.area / "macro.inc.c", **extra)

    def test_integer_arithmetic_is_restricted_and_c_style(self):
        constants = IntegerConstants("#define BASE (0x10U << 1)\n#define NEXT (BASE + 010)\n")
        self.assertEqual(constants.value("NEXT | 1"), 41)
        self.assertEqual(constants.value("-7 / 3"), -2)
        self.assertEqual(constants.value("-7 % 3"), -1)
        for expression in ['__import__("os")', "(1).__class__", "2 ** 100", "1 << 1000", "MISSING", "1.5"]:
            with self.subTest(expression=expression), self.assertRaises(ImportFailure):
                constants.value(expression)
        with self.assertRaises(ImportFailure):
            IntegerConstants("#define A B\n#define B A\n").value("A")

    def test_collision_preserves_vertices_indices_surface_groups(self):
        meshes, unsupported = parse_collision(COLLISION)
        self.assertEqual(len(meshes), 1)
        mesh = meshes[0]
        self.assertEqual(mesh["vertices"], [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]])
        self.assertEqual(mesh["triangles"], [[0, 2, 1], [0, 3, 2]])
        self.assertEqual(mesh["surfaces"], ["SURFACE_DEFAULT", "SURFACE_BURNING"])
        self.assertEqual([r["macro"] for r in unsupported], ["COL_TRI_SPECIAL", "COL_WATER_BOX_INIT", "COL_WATER_BOX"])
        self.assertEqual(unsupported[0]["args"][-1], "0x42")

    def test_collision_rejects_invalid_structure(self):
        cases = [COLLISION.replace("COL_VERTEX_INIT(4U)", "COL_VERTEX_INIT(5)"),
                 COLLISION.replace("COL_TRI(0, 2, 1)", "COL_TRI(0, 2, 8)"),
                 COLLISION.replace("COL_TRI_INIT(SURFACE_DEFAULT, 1)", "COL_TRI_INIT(SURFACE_DEFAULT, 2)"),
                 COLLISION.replace("COL_END(),", ""), "#ifdef VERSION_A\n" + COLLISION + "\n#endif"]
        for index, text in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ImportFailure):
                parse_collision(text)
        for scale in [0, -1, float("nan"), float("inf")]:
            with self.subTest(scale=scale), self.assertRaises(ImportFailure):
                parse_collision(COLLISION, scale)

    def test_multiple_meshes_keep_local_triangle_indices(self):
        meshes, _ = parse_collision(COLLISION + COLLISION.replace("authored_fixture", "other_fixture"))
        self.assertEqual([m["id"] for m in meshes], ["static_collision_0", "static_collision_1"])
        self.assertEqual(meshes[0]["triangles"], meshes[1]["triangles"])

    def test_local_import_selects_area_and_follows_local_links(self):
        level = self.load_fixture()
        stars = [c for c in level["collectibles"] if c["kind"] == "star"]
        self.assertEqual(len(stars), 2)
        self.assertEqual(stars[0]["position"], [0, 1, 0])
        self.assertEqual(stars[1]["requires"], {"red_coins": 8})
        self.assertEqual(level["spawn"]["position"], [0, .55, 0])
        self.assertAlmostEqual(level["spawn"]["yaw"], math.pi / 2)
        self.assertEqual(level["default_variant"], "star_01")
        self.assertEqual(len(level["enemies"]), 1)
        self.assertEqual(level["enemies"][0]["speed"], 0)
        self.assertEqual({c["kind"] for c in level["collectibles"]}, {"star", "coin", "red_coin"})
        report = level["metadata"]["import_report"]
        self.assertTrue(any(r.get("behavior") == "bhvUnknownClockMechanism" for r in report["unsupported_records"]))
        self.assertTrue(any(r.get("behavior") == "macro_ttc_pendulum" for r in report["unsupported_records"]))
        self.assertFalse(level["metadata"]["original_dynamic_geometry"])
        self.assertEqual(level["provenance"]["kind"], "imported_static_geometry")
        self.assertEqual(level["provenance"]["files"][0]["sha256"], hashlib.sha256(self.collision.read_bytes()).hexdigest())
        self.assertEqual(len(level["provenance"]["files"]), 3)

    def test_direct_collision_fallback_and_center_override(self):
        level = import_level(collision=self.collision)
        self.assertEqual(level["spawn"]["position"][1], .55)
        self.assertEqual(level["default_variant"], "static")
        self.assertTrue(level["metadata"]["spawn_source"].startswith("first_upward"))
        override = import_level(collision=self.collision, spawn=[2, 3, 4])
        self.assertEqual(override["spawn"]["position"], [2, 3, 4])
        with self.assertRaises(ImportFailure):
            import_level(collision=self.collision, level="../escape")

    def test_origin_urls_are_explicit_metadata_without_network_access(self):
        level = self.load_fixture(origin_url="https://example.invalid/revision/")
        self.assertEqual(level["provenance"]["files"][0]["url"],
                         "https://example.invalid/revision/levels/ttc/areas/1/collision.inc.c")
        with self.assertRaises(ImportFailure):
            import_level(collision=self.collision, origin_url="https://example.invalid/")

    def test_atomic_publication_refuses_overwrite_and_preserves_on_failure(self):
        output = self.root / "result.json"
        write_atomic(output, {"before": True})
        original = output.read_bytes()
        with self.assertRaises(ImportFailure):
            write_atomic(output, {"after": True})
        self.assertEqual(output.read_bytes(), original)
        with self.assertRaises(ValueError):
            write_atomic(output, {"invalid": float("nan")}, force=True)
        self.assertEqual(output.read_bytes(), original)
        self.assertFalse(list(self.root.glob(".result.json.*.tmp")))
        write_atomic(output, {"after": True}, force=True)
        self.assertEqual(json.loads(output.read_text()), {"after": True})

    def test_cli_local_source_and_overwrite(self):
        output = self.root / "imported.json"
        command = [sys.executable, str(ROOT / "tools" / "import_sm64.py"), "--source", str(self.root),
                   "--level", "ttc", "--area", "1", "--output", str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("STATIC", result.stdout)
        self.assertEqual(len(json.loads(output.read_text(encoding="utf8"))["meshes"][0]["triangles"]), 2)
        original = output.read_bytes()
        refused = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("--force", refused.stderr)
        self.assertEqual(output.read_bytes(), original)
        forced = subprocess.run(command + ["--force"], capture_output=True, text=True)
        self.assertEqual(forced.returncode, 0, forced.stderr)

    def test_cli_invalid_scale_publishes_nothing(self):
        output = self.root / "invalid.json"
        result = subprocess.run([sys.executable, str(ROOT / "tools" / "import_sm64.py"),
                                 "--collision", str(self.collision), "--scale", "nan", "--output", str(output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(output.exists())


class VersionConditionalTests(unittest.TestCase):
    SOURCE = "a\n#ifdef VERSION_JP\njp\n#else\nother\n#endif\nz\n#ifndef VERSION_EU\nnot_eu\n#endif\n"

    def test_branches_follow_the_chosen_version(self):
        self.assertEqual(resolve_conditionals(self.SOURCE, "jp"), "a\njp\nz\nnot_eu\n")
        self.assertEqual(resolve_conditionals(self.SOURCE, "us"), "a\nother\nz\nnot_eu\n")
        self.assertEqual(resolve_conditionals(self.SOURCE, "eu"), "a\nother\nz\n")

    def test_unknown_macros_and_expressions_are_refused(self):
        for bad in ("#ifdef SOMETHING\nx\n#endif\n", "#if VERSION_JP\nx\n#endif\n", "#ifdef VERSION_JP\nx\n", "#endif\n"):
            with self.assertRaises(ImportFailure):
                resolve_conditionals(bad, "us")
        with self.assertRaises(ImportFailure):
            resolve_conditionals(self.SOURCE, "xx")

    def test_plain_import_still_refuses_conditionals(self):
        with self.assertRaises(ImportFailure):
            parse_collision("#ifdef VERSION_JP\n#endif\n" + COLLISION)


if __name__ == "__main__":
    unittest.main()
