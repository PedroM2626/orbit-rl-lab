"""DS slide importer tests (the ROM-backed part runs only when a local ROM exists)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import import_sm64ds as ds
import import_sm64ds_slides as slides

ROM = next(iter((ROOT / "roms").glob("Super Mario 64 DS*.nds")), None) if (ROOT / "roms").is_dir() else None


class SlideHelpers(unittest.TestCase):
    def test_descriptor_files_and_unit_conversion(self):
        self.assertEqual(slides.stage_descriptor_files("high_slider")[1], "data/stage/high_slider/high_slider.kcl")
        self.assertEqual(slides.meters([1470, -4710, 128]), [14.7, -47.1, 1.28])


@unittest.skipIf(ROM is None, "local Super Mario 64 DS ROM is not available")
class LocalRomSlides(unittest.TestCase):
    def test_both_slides_have_original_collision_entrance_coins_and_a_finish(self):
        rom = ROM.read_bytes()
        files = ds.nitrofs_files(rom)
        expected = {"ccm_slide": 72, "ttm_slide": 47, "rainbow_cruise": 78}
        for spec in slides.SLIDES:
            level = slides.build_slide(spec, rom, files)
            self.assertEqual(level["metadata"]["coins"], expected[spec["id"]])
            self.assertGreater(len(level["meshes"][0]["triangles"]), 1000)
            if spec["finish_units"] is None:
                self.assertNotIn("terrain", level)
                self.assertNotIn("goal_star", level["variants"][0])
                continue
            self.assertEqual(level["terrain"], "slide")
            self.assertEqual(level["variants"][0]["goal_star"], "slide_finish")
            self.assertEqual(level["bounds"]["min"][1], spec["kill_y_units"] / 100.0)


if __name__ == "__main__":
    unittest.main()
