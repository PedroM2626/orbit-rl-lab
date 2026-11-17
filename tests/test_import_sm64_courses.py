"""Course importer: naming and failure modes (the real import is checked by tests/retail_levels.rs)."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import import_sm64 as static  # noqa: E402
import import_sm64_courses as courses  # noqa: E402

SOURCE = ROOT / "local_assets" / "sm64_source"


class CourseImporterTests(unittest.TestCase):
    def test_course_table_leaves_out_the_courses_with_their_own_importers(self):
        for folder in ("rr", "ttc", "pss", "totwc", "castle_inside"):
            self.assertNotIn(folder, courses.COURSES)
        self.assertEqual(courses.COURSES["bob"], "Bob-omb Battlefield")

    def test_a_missing_collision_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(static.ImportFailure):
                courses.import_course(folder, "bob")

    @unittest.skipUnless((SOURCE / "levels" / "bob" / "areas" / "1" / "collision.inc.c").exists(), "the decompilation checkout is not present")
    def test_bob_has_two_stars_and_a_named_level(self):
        document = courses.import_course(SOURCE, "bob")
        self.assertEqual(document["id"], "sm64_bob_static")
        self.assertIn("Bob-omb Battlefield", document["name"])
        self.assertEqual(sum(1 for c in document["collectibles"] if c["kind"] == "star"), 2)
        self.assertGreater(len(document["metadata"]["import_report"]["unsupported_records"]), 0)


if __name__ == "__main__":
    unittest.main()
