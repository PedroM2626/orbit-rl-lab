"""Reject filtered, unsafe and goal-free substitutes for the new DS completion."""
import copy
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_redcoin_evidence import evidence_errors


class DSRedCoinEvidence(unittest.TestCase):
    def test_actual_replays_pass_and_partial_or_unsafe_claims_fail(self):
        report = json.loads((ROOT / "benchmarks/ds_redcoin_slow_completion_20261125.json").read_text(encoding="utf8"))
        self.assertEqual(evidence_errors(ROOT, report), [])
        for field, value in (("red_coins", 7), ("success", False), ("health", 7), ("deaths", 1),
                             ("collected", []), ("steps", 1206)):
            bad = copy.deepcopy(report)
            bad["raw_replays"][0]["full_native_states"][0][field] = value
            with self.subTest(field=field):
                self.assertTrue(evidence_errors(ROOT, bad))
        bad = copy.deepcopy(report)
        bad["raw_replays"].pop()
        self.assertTrue(evidence_errors(ROOT, bad))
        bad = copy.deepcopy(report)
        bad["entered_rl_training"] = True
        self.assertTrue(evidence_errors(ROOT, bad))
        # A normal Linux LF checkout must retain the proof recorded on Windows.
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder)
            for name in ("levels/ttc_ds_original.json", "examples/sequences/ttc_ds_red_coins_slow.json",
                         "examples/sequences/ttc_ds_red_coins_slow.npz", "benchmarks/course_sequences.json",
                         report["source_archive"]):
                destination = fixture / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = (ROOT / name).read_bytes()
                destination.write_bytes(data.replace(b"\r\n", b"\n") if name.endswith(".json") else data)
            self.assertEqual(evidence_errors(fixture, report), [])
            path = fixture / "examples/sequences/ttc_ds_red_coins_slow.json"
            changed = json.loads(path.read_text(encoding="utf8"))
            changed["controls"][0][0] = 0 if changed["controls"][0][0] == 1 else 1
            path.write_text(json.dumps(changed), encoding="utf8")
            self.assertTrue(evidence_errors(fixture, report))


if __name__ == "__main__":
    unittest.main()
