"""Native expiry/snapshot checks for the importer's source-derived timer."""
import json
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from import_sm64ds import star_switch_frames
from mario_rl import BatchEnv
from ds_star_switch_evidence import evidence_errors


class StarSwitchTiming(unittest.TestCase):
    def test_timed_evidence_rejects_removed_failures_or_invented_deadline_success(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        measured = json.loads((ROOT / "benchmarks/ds_star_switch_deadline_20261124.json").read_text())
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("failure", "deadline", "source", "scope"):
            report = copy.deepcopy(measured)
            if kind == "failure":
                report["untimed_inputs_on_timed_level"][0]["successes"] = 8
            elif kind == "deadline":
                report["accepted"][0]["controls_after_switch"] = 999
            elif kind == "source":
                report["primary_source"]["git_blob"] = "different-code"
            else:
                report["level_changes"].append("/player_physics/run_speed")
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))

    def test_nominal_timer_expires_and_snapshot_restores_remaining_time(self):
        for raw, expected in ((30, 300), (0, 400), (255, 400)):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "level.json"
                path.write_text(json.dumps({
                    "schema_version": 1, "id": "star_timer", "name": "Timer", "physics_profile": "mario64_ds",
                    "spawn": {"position": [0, .45, 0]},
                    "bounds": {"min": [-60, -10, -60], "max": [60, 50, 60]},
                    "default_variant": "main", "variants": [{"id": "main", "goal_star": "star", "max_steps": 1000}],
                    "platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [100, 1, 100]}],
                    "switches": [{"id": "switch", "kind": "step", "position": [0, 0, 0], "radius": 1.52}],
                    "collectibles": [{"id": "star", "kind": "star", "position": [20, .5, 0], "spawn": {"trigger": "switch", "source": "switch", "at": "authored", "lifetime_steps": star_switch_frames(raw)}}],
                }))
                with BatchEnv(path) as env:
                    action = np.zeros((1, 5), dtype=np.float32)
                    env.step(action)
                    self.assertIn("switch", env.state()["activated_switches"])
                    # The generic TTL includes the activation control itself.
                    for _ in range(expected - 2):
                        env.step(action)
                    self.assertNotIn("star", env.state()["expired_collectibles"])
                    with env.snapshot() as saved:
                        before = env.state()
                        env.step(action)
                        self.assertIn("star", env.state()["expired_collectibles"])
                        self.assertFalse(env.state()["success"])
                        env.restore(saved)
                        self.assertEqual(env.state(), before)
                        env.step(action)
                        self.assertIn("star", env.state()["expired_collectibles"])


if __name__ == "__main__":
    unittest.main()
