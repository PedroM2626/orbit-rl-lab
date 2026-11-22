"""Prevent stale or incompatible measurements being labelled as current results."""

import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from benchmark import select_binary, validate_measurement


class BenchmarkReports(unittest.TestCase):
    def test_stale_default_is_rejected_and_current_cache_can_be_selected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "src").mkdir()
            source = root / "src/lib.rs"
            source.write_text("source")
            default = (
                root
                / "target/release"
                / ("mario-rl.exe" if os.name == "nt" else "mario-rl")
            )
            default.parent.mkdir(parents=True)
            default.write_bytes(b"old executable")
            current = root / "cache/current"
            current.parent.mkdir()
            current.write_bytes(b"new executable")
            os.utime(default, ns=(1_000_000_000, 1_000_000_000))
            os.utime(source, ns=(2_000_000_000, 2_000_000_000))
            os.utime(current, ns=(3_000_000_000, 3_000_000_000))
            with self.assertRaisesRegex(ValueError, "newer"):
                select_binary(root)
            self.assertEqual(select_binary(root, current), (current.resolve(), False))
            self.assertEqual(
                select_binary(root, allow_stale=True), (default.resolve(), True)
            )

    def test_debug_wrong_work_and_nonfinite_rates_are_rejected(self):
        valid = {
            "num_envs": 8,
            "batch_steps": 100,
            "threads": 2,
            "transitions": 800,
            "seconds": 0.5,
            "transitions_per_second": 1600,
            "reward_checksum": -2,
            "includes_observations": True,
            "includes_resets": True,
            "rendering": False,
            "build": "release",
        }
        validate_measurement(valid, 8, 100, 2)
        for key, value in (
            ("build", "debug"),
            ("threads", 1),
            ("transitions", 799),
            ("rendering", True),
            ("transitions_per_second", 800),
            ("seconds", 0),
            ("seconds", float("nan")),
        ):
            with self.subTest(key=key, value=value):
                wrong = copy.copy(valid)
                wrong[key] = value
                with self.assertRaises(ValueError):
                    validate_measurement(wrong, 8, 100, 2)


if __name__ == "__main__":
    unittest.main()
