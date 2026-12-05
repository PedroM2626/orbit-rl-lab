"""Tests for the generalized Super Mario 64 DS loose-stage importer."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import import_sm64ds_stages as stages

ROM = next(iter((ROOT / "roms").glob("Super Mario 64 DS*.nds")), None) if (ROOT / "roms").is_dir() else None


@unittest.skipIf(ROM is None, "local Super Mario 64 DS ROM is not available")
class LocalRomStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = stages.load_rom_context(ROM)

    def test_all_loose_rom_stages_are_discovered(self):
        available = stages.list_loose_stages(self.ctx)
        self.assertGreaterEqual(len(available), 47)
        for stage, _ in stages.MAIN_COURSES:
            self.assertIn(stage, available)

    def test_all_fourteen_main_courses_decode_kcl_clps_and_entrances(self):
        for stage, title in stages.MAIN_COURSES:
            level = stages.build_stage(self.ctx, stage, display_name=title)
            self.assertEqual(level["id"], f"sm64ds_{stage}_static")
            self.assertGreater(len(level["meshes"][0]["triangles"]), 500)
            self.assertGreater(level["metadata"]["clps_entries"], 0)
            self.assertIn("LVL_Overlay", level["metadata"]["spawn_source"])
            self.assertIn("ds_floor_classes", level["player_physics"])
            self.assertGreater(len(level["player_physics"]["ds_floor_classes"]), 0)
            self.assertIsNotNone(level["provenance"]["level_overlay"]["overlay_id"])


if __name__ == "__main__":
    unittest.main()
