"""DS slide importer tests (the ROM-backed part runs only when a local ROM exists)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import import_sm64ds as ds
import import_sm64ds_slides as slides

ROM = next(iter((ROOT / "roms").glob("Super Mario 64 DS*.nds")), None) if (ROOT / "roms").is_dir() else None


def synthetic_narc():
    """A NARC holding data/stage/x/x.kcl ("abc") and data/stage/x/x.bin ("defg")."""
    import struct
    # BTNF: four directory nodes (root, data, stage, x), then the four name streams.
    streams = [bytes([0x84]) + b"data" + struct.pack("<H", 0xF001) + b"\0",
               bytes([0x85]) + b"stage" + struct.pack("<H", 0xF002) + b"\0",
               bytes([0x81]) + b"x" + struct.pack("<H", 0xF003) + b"\0",
               bytes([5]) + b"x.kcl" + bytes([5]) + b"x.bin" + b"\0"]
    offsets, cursor = [], 4 * 8
    for stream in streams:
        offsets.append(cursor)
        cursor += len(stream)
    nodes = b"".join(struct.pack("<IHH", offsets[i], 0, 4 if i == 0 else 0xF000 + i - 1) for i in range(4))
    names = nodes + b"".join(streams)
    names += b"\0" * (-len(names) % 4)
    btnf = b"BTNF" + struct.pack("<I", 8 + len(names)) + names
    btaf = b"BTAF" + struct.pack("<I", 8 + 4 + 16) + struct.pack("<HH", 2, 0) + struct.pack("<IIII", 0, 3, 4, 8)
    gmif = b"GMIF" + struct.pack("<I", 8 + 8) + b"abc\0defg"
    body = btaf + btnf + gmif
    return b"NARC" + struct.pack("<HHIHH", 0xFFFE, 0x0100, 16 + len(body), 16, 3) + body


class SlideHelpers(unittest.TestCase):
    def test_narc_children_expose_the_files_of_an_archive_with_absolute_offsets(self):
        narc = synthetic_narc()
        rom = b"\0" * 100 + narc
        entry = ds.NitroFile(file_id=1, path="ARCHIVE/vs.narc", offset=100, size=len(narc))
        children = slides.narc_children(rom, entry)
        self.assertEqual(sorted(children), ["data/stage/x/x.bin", "data/stage/x/x.kcl"])
        kcl, binary = children["data/stage/x/x.kcl"], children["data/stage/x/x.bin"]
        self.assertEqual(rom[kcl.offset:kcl.offset + kcl.size], b"abc")
        self.assertEqual(rom[binary.offset:binary.offset + binary.size], b"defg")
        with self.assertRaises(ds.FormatError):
            slides.narc_children(b"\0" * 200, ds.NitroFile(file_id=0, path="x", offset=0, size=200))

    def test_inferred_ends_are_the_highest_and_lowest_upward_triangles(self):
        mesh = {"vertices": [[0, 10, 0], [0, 10, 1], [1, 10, 0], [0, 0, 5], [0, 0, 6], [1, 0, 5]], "triangles": [[0, 1, 2], [3, 4, 5]]}
        start, end = slides.inferred_ends(mesh)
        self.assertAlmostEqual(start[1], 10)
        self.assertAlmostEqual(end[1], 0)

    def test_descriptor_files_and_unit_conversion(self):
        self.assertEqual(slides.stage_descriptor_files("high_slider")[1], "data/stage/high_slider/high_slider.kcl")
        self.assertEqual(slides.meters([1470, -4710, 128]), [14.7, -47.1, 1.28])


@unittest.skipIf(ROM is None, "local Super Mario 64 DS ROM is not available")
class LocalRomSlides(unittest.TestCase):
    def test_both_slides_have_original_collision_entrance_coins_and_a_finish(self):
        rom = ROM.read_bytes()
        files = ds.nitrofs_files(rom)
        expected = {"ccm_slide": 72, "ttm_slide": 47, "rainbow_cruise": 78, "pss_slide": 50}
        for spec in slides.SLIDES:
            stage_files = {**files, **slides.narc_children(rom, files[spec["archive"]])} if spec.get("archive") else files
            level = slides.build_slide(spec, rom, stage_files)
            self.assertEqual(level["metadata"]["coins"], expected[spec["id"]])
            self.assertGreater(len(level["meshes"][0]["triangles"]), 1000)
            self.assertIsNotNone(level["provenance"]["level_overlay"])
            self.assertNotIn("inferred", level["metadata"]["spawn_source"])
            if spec["id"] == "pss_slide":
                self.assertEqual(level["provenance"]["level_overlay"]["overlay_id"], 37)
                self.assertEqual(level["provenance"]["level_overlay"]["archive"], "ARCHIVE/vs3.narc")
            if spec["id"] == "rainbow_cruise":
                self.assertEqual(level["metadata"]["moving_meshes"], 52)
                carpets = [m for m in level["meshes"][1:] if "carpet" in m["id"]]
                self.assertEqual(len(carpets), 4)
                self.assertTrue(all(len(c["motion"]["path"]) >= 2 for c in carpets))
            if spec["finish_units"] is None:
                self.assertNotIn("terrain", level)
                self.assertNotIn("goal_star", level["variants"][0])
                continue
            self.assertEqual(level["terrain"], "slide")
            self.assertEqual(level["variants"][0]["goal_star"], "slide_finish")
            if spec["kill_y_units"] is not None:
                self.assertEqual(level["bounds"]["min"][1], spec["kill_y_units"] / 100.0)


if __name__ == "__main__":
    unittest.main()
