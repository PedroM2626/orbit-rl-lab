"""Sunshine parameter-table reader tests (synthetic data; the real disc is optional)."""
from pathlib import Path
import os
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
    def test_nominal_nozzle_rates_preserve_capacity_and_source_trigger_units(self):
        params={"mario/watergun/nozzletrgrocket.prm":{"mAmountMax":2100,"mNum":1,"mDecRate":35,
                "mInsidePressureDec":105,"mInsidePressureMax":8000,"mTriggerTime":5},
                "mario/watergun/nozzletrghover.prm":{"mAmountMax":10000,"mNum":1,"mDecRate":1,"mTriggerTime":360}}
        result=sms_params.nozzle_settings(params)
        self.assertAlmostEqual(result["rocket"]["charge_seconds"],8000/45/120)
        self.assertAlmostEqual(result["rocket"]["rocket_cost_fraction"],1/12)
        self.assertAlmostEqual(result["hover"]["max_active_seconds"],3)
        self.assertAlmostEqual(result["hover"]["drain_fraction_per_second"],0.012)
        self.assertAlmostEqual(sms_params.nozzle_settings(params,60)["hover"]["max_active_seconds"],6)
        self.assertEqual(sms_params.nozzle_settings({}),{})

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


ROM_DIR=Path(os.environ.get("MARIO_RL_ROM_DIR",ROOT / "roms"))
DISC = next(iter(ROM_DIR.glob("Super Mario Sunshine*")), None) if ROM_DIR.is_dir() else None


@unittest.skipIf(DISC is None, "local Sunshine image is not available")
class LocalDisc(unittest.TestCase):
    def test_the_simulators_constants_match_the_disc(self):
        import gc_image
        if DISC.suffix.lower() == ".rvz" and gc_image.zstandard is None:
            self.skipTest("an RVZ image needs the zstandard package: pip install -e \"python[import]\"")
        with gc_image.Image(DISC) as image:
            params = sms_params.load_params(gc_image.FileSystem(image))
        self.assertEqual(sms_params.calibration_mismatches(params), [])
        self.assertEqual(params["mario/hhover.prm"]["mBrake"], 0.985)


if __name__ == "__main__":
    unittest.main()
