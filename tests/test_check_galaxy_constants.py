import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_galaxy_constants as constants  # noqa: E402


def image(second, **values):
    """A made-up memory image with one table for each character."""
    data = bytearray(0x3000)
    for start, who in ((0x100, "mario"), (0x1100, "luigi")):
        struct.pack_into(">9f", data, start, *constants.JUMPS[who])
        shift = 4 if second else 0
        struct.pack_into(">f", data, start + 0x254 + shift, 0.8)
        for name, value in values.items():
            offset, kind, extra = constants.FIELDS[name]
            struct.pack_into(">" + kind, data, start + offset + (extra if second else 0), value)
    return bytes(data)


class GalaxyConstantsTest(unittest.TestCase):
    def test_both_layouts(self):
        for second, game in ((False, "RMGE01"), (True, "SB4E01")):
            data = image(second, walk_speed=15.0, slow_start_frames=20, turn_step=0.15)
            found, luigi = constants.constants(data, "luigi")
            self.assertEqual(found, game)
            self.assertEqual(luigi["walk_speed"], 15.0)
            self.assertEqual(luigi["slow_start_frames"], 20)
            self.assertAlmostEqual(luigi["turn_step"], 0.15)
            self.assertAlmostEqual(luigi["third_jump"], 34.71)

    def test_an_image_without_the_table_is_refused(self):
        with self.assertRaises(ValueError):
            constants.constants(bytes(0x1000), "mario")

    def test_the_defaults_of_the_simulator_are_read(self):
        rust = constants.defaults((ROOT / "src/avatar.rs").read_text(encoding="utf-8"))
        self.assertEqual(rust["walk_speed"], 15.0)
        self.assertEqual(rust["ready_frames"], 20)
        self.assertGreaterEqual(sum(name in rust for name in constants.FIELDS), 12)


if __name__ == "__main__":
    unittest.main()
