import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_petari_slope as slope  # noqa: E402

UP = np.array([0.0, 1.0, 0.0])


def floor(degrees):
    return np.array([math.sin(math.radians(degrees)), math.cos(math.radians(degrees)), 0.0])


class PetariSlopeTest(unittest.TestCase):
    def test_the_slide_gains_a_hundredth_of_a_unit_per_degree(self):
        moved, after = slope.slide_frame(np.zeros(3), floor(50), UP)
        self.assertAlmostEqual(float(np.linalg.norm(moved)), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(after)), 0.5)
        self.assertAlmostEqual(float(after.dot(floor(50))), 0.0)

    def test_a_fast_slide_loses_a_fifth_of_what_is_over_the_top(self):
        down = slope.downhill(floor(50), UP)
        for braked, top in ((False, 22.0), (True, 20.0)):
            after = slope.slide_frame(down * 30, floor(50), UP, braked)[1]
            self.assertAlmostEqual(float(np.linalg.norm(after)), 0.8 * 30.5 + 0.2 * top)

    def test_a_trace_is_compared_frame_by_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            slide, raw, rows = np.zeros(3), [], []
            for i in range(6):
                if i:
                    slide = slope.slide_frame(slide, floor(50), UP)[1]
                b = bytearray(0x910)
                struct.pack_into(">2I", b, 8, 1 << 30, 1 << 28)
                struct.pack_into(">3f", b, 0x368, *floor(50))
                wrong = np.array([0, 0, 0.5 if i == 5 else 0])
                struct.pack_into(">3f", b, 0x8F8, *(slide + wrong))
                raw.append(np.frombuffer(bytes(b), np.uint8))
                rows.append(json.dumps({"position": [0, 0, 0], "gravity": [0, -1, 0]}))
            np.savez(folder / "mario_bytes.npz", raw=np.array(raw))
            (folder / "summary.json").write_text('{"game": "RMGE01"}', encoding="utf-8")
            (folder / "frames.jsonl").write_text("\n".join(rows), encoding="utf-8")
            report = slope.check(folder)
        self.assertEqual((report["frames"], report["within_1e2"]), (5, 4))


if __name__ == "__main__":
    unittest.main()
