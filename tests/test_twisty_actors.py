"""Original Twisty actor interactions, using synthetic archives and optional disc data."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from import_galaxy import GalaxyImporter
from test_import_galaxy import archive, bcsv, kcl, stage_row, write_fixture


class CrystalImportTests(unittest.TestCase):
    def test_crystal_collision_is_gated_by_its_original_dead_switch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(
                root,
                extra_child={
                    "jmp/Placement/Common/ObjInfo": bcsv(
                        [
                            stage_row("CrystalCageOpa", SW_DEAD=55),
                            stage_row("YoshiEgg", SW_APPEAR=55),
                            stage_row("SwitchSynchronizerReverse", SW_A=56, SW_B=55),
                        ]
                    )
                },
            )
            (root / "ObjectData/CrystalCageOpa.arc").write_bytes(
                archive({"CrystalCageOpa.kcl": kcl()})
            )
            level = GalaxyImporter(root, "TestGalaxy").build()
            cage = level["breakables"][0]
            self.assertEqual(cage["break_signal"], "ChildZone:55")
            self.assertEqual(cage["attack"], "any")
            mesh = next(
                m for m in level["meshes"] if m.get("block_signal") == "ChildZone:55"
            )
            self.assertTrue(mesh["triangles"])
            self.assertEqual(level["signal_logic"][0]["input"], "ChildZone:55")
            self.assertEqual(level["import_report"]["mapped"]["breakable_crystals"], 1)
            egg = next(c for c in level["collectibles"] if c["kind"] == "yoshi_egg")
            self.assertEqual(egg["spawn"]["source"], cage["id"])
            self.assertIn("yoshi", level)


if __name__ == "__main__":
    unittest.main()
