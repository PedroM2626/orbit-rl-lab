"""Sunshine parameter-table reader tests (synthetic data; the real disc is optional)."""
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sms_params


def prm(entries):
    out = struct.pack(">I", len(entries))
    for name, size, raw in entries:
        encoded = name.encode()
        out += struct.pack(">HH", 0x1234, len(encoded)) + encoded + struct.pack(">HH", 0, size) + raw
    return out


class ParserTests(unittest.TestCase):
    def test_floats_ints_and_small_values_decode(self):
        data = prm([("mSpeed", 4, struct.pack(">f", 32.0)), ("mCount", 4, struct.pack(">i", 2100)), ("mAngle", 2, struct.pack(">h", -8192)),
                    ("mFlag", 1, b"\x01")])
        self.assertEqual(sms_params.parse_prm(data), {"mSpeed": 32.0, "mCount": 2100, "mAngle": -8192, "mFlag": 1})

    def test_malformed_files_fail_explicitly(self):
        good = prm([("mSpeed", 4, struct.pack(">f", 1.0))])
        for bad in (b"", good + b"\0", good[:-2]):
            with self.assertRaises(sms_params.ParamError):
                sms_params.parse_prm(bad)

    def test_calibration_reports_missing_and_different_values(self):
        params = {path: {} for path, _, _ in sms_params.CALIBRATION}
        for path, name, expected in sms_params.CALIBRATION:
            params[path][name] = expected
        self.assertEqual(sms_params.calibration_mismatches(params), [])
        params["mario/run.prm"]["mMaxSpeed"] = 30.0
        del params["mario/jump.prm"]["mGravity"]
        found = {(m["file"], m["name"]): m["disc"] for m in sms_params.calibration_mismatches(params)}
        self.assertEqual(found, {("mario/run.prm", "mMaxSpeed"): 30.0, ("mario/jump.prm", "mGravity"): None})


DISC = next(iter((ROOT / "roms").glob("Super Mario Sunshine*")), None) if (ROOT / "roms").is_dir() else None


@unittest.skipIf(DISC is None, "local Sunshine image is not available")
class LocalDisc(unittest.TestCase):
    def test_the_simulators_constants_match_the_disc(self):
        import gc_image
        with gc_image.Image(DISC) as image:
            params = sms_params.load_params(gc_image.FileSystem(image))
        self.assertEqual(sms_params.calibration_mismatches(params), [])
        self.assertEqual(params["mario/hhover.prm"]["mBrake"], 0.985)


if __name__ == "__main__":
    unittest.main()
