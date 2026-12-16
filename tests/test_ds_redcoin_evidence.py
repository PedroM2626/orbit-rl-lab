"""Reject filtered, unsafe and goal-free substitutes for the new DS completion."""
import copy
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ds_redcoin_evidence import evidence_errors, fast_evidence_errors


class DSRedCoinEvidence(unittest.TestCase):
    def test_fast_proof_retains_raw_msvc_failures_and_real_feedback_successes(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        report = json.loads((ROOT / "benchmarks/ds_redcoin_fast_completion_20261125.json").read_text(encoding="utf8"))
        self.assertEqual(fast_evidence_errors(ROOT, report), [])
        for kind in ("claimed_raw_portability", "missing_raw", "missing_feedback", "restore", "incomplete_goal", "original_game"):
            bad = copy.deepcopy(report)
            if kind == "claimed_raw_portability":
                bad["raw_replays"][1]["successes"] = 8
            elif kind == "missing_raw":
                bad["raw_replays"].pop()
            elif kind == "missing_feedback":
                bad["feedback_replays"].pop()
            elif kind == "restore":
                bad["feedback_replays"][1]["controlled_restore_calls"] = 1
            elif kind == "incomplete_goal":
                bad["feedback_replays"][1]["states"][0]["red_coins"] = 7
            else:
                bad["original_game_equivalence"] = True
            with self.subTest(kind=kind):
                self.assertTrue(fast_evidence_errors(ROOT, bad))
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder)
            for name in ("levels/ttc_ds_original.json", "examples/sequences/ttc_ds_red_coins_fast.json",
                         "examples/sequences/ttc_ds_red_coins_fast.npz", "benchmarks/course_sequences.json", "benchmarks/ds_measured_responses_20261201.json", "benchmarks/sources/ds_measured_responses_20261201.zip", "benchmarks/ds_random_clock_20261202.json", "benchmarks/sources/ds_random_clock_20261202.zip",
                         "benchmarks/ds_fixed_clocks_20261202.json", "benchmarks/sources/ds_fixed_clocks_20261202.zip",
                         "benchmarks/ds_ground_pound_20261202.json", "benchmarks/sources/ds_ground_pound_20261202.zip",
                         report["source_archive"]):
                destination = fixture / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                content = (ROOT / name).read_bytes()
                destination.write_bytes(content.replace(b"\r\n", b"\n") if name.endswith(".json") else content)
            self.assertEqual(fast_evidence_errors(fixture, report), [])

    def test_actual_replays_pass_and_partial_or_unsafe_claims_fail(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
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
                         "examples/sequences/ttc_ds_red_coins_slow.npz", "benchmarks/course_sequences.json", "benchmarks/ds_measured_responses_20261201.json", "benchmarks/sources/ds_measured_responses_20261201.zip", "benchmarks/ds_random_clock_20261202.json", "benchmarks/sources/ds_random_clock_20261202.zip",
                         "benchmarks/ds_fixed_clocks_20261202.json", "benchmarks/sources/ds_fixed_clocks_20261202.zip",
                         "benchmarks/ds_ground_pound_20261202.json", "benchmarks/sources/ds_ground_pound_20261202.zip",
                         report["source_archive"]):
                destination = fixture / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = (ROOT / name).read_bytes()
                destination.write_bytes(data.replace(b"\r\n", b"\n") if name.endswith(".json") else data)
            self.assertEqual(evidence_errors(fixture, report), [])
            # The proof is for the route and level it was made on: a level that is neither that
            # one nor the one with the measured responses does not carry it.
            path = fixture / "levels/ttc_ds_original.json"
            changed = json.loads(path.read_text(encoding="utf8"))
            changed["spawn"]["position"][0] += 1
            path.write_text(json.dumps(changed), encoding="utf8")
            self.assertTrue(evidence_errors(fixture, report))


if __name__ == "__main__":
    unittest.main()
