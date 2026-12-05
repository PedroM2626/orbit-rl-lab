"""Tests for Super Mario Sunshine main-course import and opt-in extra actors."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import import_sunshine as sms
import sms_equipment
import sms_params
from gc_image import FileSystem, Image

DISC = next(iter((ROOT / "roms").glob("Super Mario Sunshine*.rvz")), None) if (ROOT / "roms").is_dir() else None
try:
    import zstandard  # noqa: F401
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False


@unittest.skipIf(DISC is None or not HAS_ZSTD, "local Super Mario Sunshine RVZ or zstandard is not available")
class LocalSunshineMainAndActors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._img = Image(DISC)
        cls.fs = FileSystem(cls._img)
        params = sms_params.load_params(cls.fs)
        cls.movement = {"units_to_m_s": sms_params.UNITS_TO_M_S, "nozzle_settings": sms_params.nozzle_settings(params)}
        cls.contexts = sms_equipment.stage_archives(cls.fs.read("data/stageArc.bin"), sms.scan_nodes)

    @classmethod
    def tearDownClass(cls):
        cls._img.close()

    def test_all_nine_main_courses_import_collision_and_metadata(self):
        for name in sms.MAIN_COURSE_SCENES:
            data = self.fs.read(f"data/scene/{name}.szs")
            info = {"movement_parameters": self.movement, "stage_contexts": self.contexts.get(name, [])}
            doc = sms.build_level(name, data, info, extra_actors=True, main_course=True)
            self.assertEqual(doc["id"], f"sunshine_{name}_main")
            self.assertGreater(len(doc["meshes"][0]["triangles"]), 3000)
            self.assertIn("main course", doc["name"])

    def test_extra_actors_opt_in_ports_buoys_and_missing_enemies_without_changing_default(self):
        for scene, min_float, min_enemies in (
            ("dolpic_ex0", 6, 8),
            ("dolpic_ex3", 0, 4),
            ("coro_ex4", 0, 2),
            ("coro_ex6", 0, 3),
            ("mare_ex0", 0, 4),
            ("monte_ex0", 0, 4),
        ):
            data = self.fs.read(f"data/scene/{scene}.szs")
            info = {"movement_parameters": self.movement, "stage_contexts": self.contexts.get(scene, [])}
            base = sms.build_level(scene, data, info, extra_actors=False)
            extra = sms.build_level(scene, data, info, extra_actors=True)
            self.assertEqual(base["import_report"].get("float_on_sea_actors", 0), 0)
            self.assertEqual(base["import_report"].get("extra_actor_enemies", 0), 0)
            self.assertGreaterEqual(extra["import_report"].get("float_on_sea_actors", 0), min_float)
            self.assertGreaterEqual(extra["import_report"].get("extra_actor_enemies", 0), min_enemies)
            if min_float > 0:
                float_meshes = [m for m in extra["meshes"] if (m.get("motion") or {}).get("float_on_sea")]
                self.assertGreaterEqual(len(float_meshes), min_float)
            if scene == "coro_ex4":
                hamus = [e for e in extra["enemies"] if e.get("kind") in ("sms_hamukuri", "sms_hamukuri_launcher")]
                self.assertGreater(len(hamus), 0)


if __name__ == "__main__":
    unittest.main()
