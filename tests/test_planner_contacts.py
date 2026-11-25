"""Native support contacts stay real when an offline search uses a shorter dwell."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from plan_course import HopSearch

try:
    READY = _find_library(None).is_file()
except FileNotFoundError:
    READY = False


@unittest.skipUnless(READY, "needs a built native library")
class PlannerContacts(unittest.TestCase):
    def test_short_budget_can_accept_real_contact_without_changing_default_dwell(self):
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "contact.json"
            level.write_text(json.dumps({"schema_version": 1, "id": "contact", "name": "Contact budget",
                "spawn": {"position": [0, .45, 0]},
                "bounds": {"min": [-20, -10, -20], "max": [20, 20, 20]},
                "platforms": [{"id": "floor", "position": [0, -.5, 0], "size": [40, 1, 40]}]}), encoding="utf8")
            with BatchEnv(level) as source:
                for _ in range(8):
                    source.step(np.zeros((1, 5), np.float32))
                before = source.state()
                self.assertTrue(before["grounded"])
                search = HopSearch(level, "", modes=["walk"], gains=[7], preserve_health=True)
                try:
                    with source.snapshot() as snapshot:
                        self.assertIsNone(search.choose(snapshot, before["position"], horizon=2,
                            arrival_radius=.2, minimum_survival=1))
                        result = search.choose(snapshot, before["position"], horizon=2,
                            arrival_radius=.2, minimum_survival=1, grounded_frames=1)
                        self.assertIsNotNone(result)
                        self.assertTrue(result[1]["grounded_endpoint"])
                        self.assertEqual(source.state(), before)
                        for invalid in (0, -1, 1.5, True, float("nan")):
                            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "grounded_frames"):
                                search.choose(snapshot, before["position"], grounded_frames=invalid)
                    for action in result[0]:
                        source.step(action[None])
                    after = source.state()
                    self.assertTrue(after["grounded"])
                    self.assertEqual(after["health"], 8)
                    self.assertEqual(after["deaths"], 0)
                    self.assertFalse(after["terminated"] or after["truncated"])
                    self.assertLess(np.linalg.norm(np.array(after["position"]) - before["position"]), .2)
                finally:
                    search.close()

    def test_invalid_steering_menu_is_rejected_before_loading_a_level(self):
        for gains in ([], [0], [-1], [float("nan")], [float("inf")], None, ["bad"]):
            with self.subTest(gains=gains), self.assertRaisesRegex(ValueError, "steering gains"):
                HopSearch(ROOT / "does-not-exist.json", "", gains=gains)


if __name__ == "__main__":
    unittest.main()
