import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sms_timing import red_coin_timing


class RedCoinTiming(unittest.TestCase):
    def test_nominal_disc_values_and_signed_source_defaults(self):
        for raw, seconds, steps in ((720, 60, 1800), (900, 75, 2250), (1080, 90, 2700), (1440, 120, 3600)):
            timing = red_coin_timing(raw)
            self.assertEqual((timing["seconds"], timing["lifetime_steps"]), (seconds, steps))
            self.assertFalse(timing["defaulted"])
        for raw in (0, 0x80000000, 0xFFFFFFFF):
            timing = red_coin_timing(raw)
            self.assertEqual((timing["internal_units"], timing["seconds"], timing["lifetime_steps"]), (1200, 10, 300))
            self.assertTrue(timing["defaulted"])

    def test_fractional_control_ticks_expire_at_or_after_the_nominal_duration(self):
        self.assertEqual(red_coin_timing(1)["lifetime_steps"], 3)
        self.assertEqual(red_coin_timing(3)["lifetime_steps"], 8)
        self.assertEqual(red_coin_timing(1, control_hz=120)["lifetime_steps"], 10)
        for raw in range(1, 50):
            timing = red_coin_timing(raw)
            self.assertGreaterEqual(timing["lifetime_steps"] / 30, timing["seconds"])
            self.assertLess(timing["lifetime_steps"] / 30 - timing["seconds"], 1 / 30)

    def test_malformed_words_rates_and_signed_multiplication_overflow_are_rejected(self):
        for raw in (-1, 0x100000000, 214748365, True, 1.0, None):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                red_coin_timing(raw)
        for hz in (0, -1, 30.0, True):
            with self.subTest(hz=hz), self.assertRaises(ValueError):
                red_coin_timing(720, hz)
