"""The imported Galaxy courses carry exactly the measured responses of tools/galaxy_responses.py."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from galaxy_responses import COURSE_RESPONSES, GALAXY_MOVES, GROUND_RESPONSE, add_measured_responses, without_responses
from galaxy_apply_responses import LEVELS
from dolphin_scenario_compare import action


class GalaxyResponses(unittest.TestCase):
    def test_camera_heading_rotates_stick_but_leaves_buttons_unchanged(self):
        self.assertEqual(action(["w", "jump"]).tolist(), [0, -1, 1, 0, 0])
        self.assertEqual(action(["w", "d", "spin"], heading=(1, 0)).tolist(), [1, 1, 0, 0, 1])
        self.assertEqual(action(["s", "a", "crouch"], heading=(1, 0)).tolist(), [-1, -1, 0, 1, 0])
        self.assertEqual(action(["a", "d", "w", "s"], heading=(1, 0)).tolist(), [0, 0, 0, 0, 0])

    def test_every_course_has_the_figures_of_the_tool(self):
        for name in LEVELS:
            with self.subTest(level=name):
                physics = json.loads((ROOT / f"levels/{name}.json").read_text(encoding="utf-8-sig"))["player_physics"]
                for key, value in COURSE_RESPONSES.items():
                    self.assertEqual(physics[key], value, key)

    def test_the_tables_have_the_lengths_the_native_struct_reads(self):
        self.assertEqual(len(GALAXY_MOVES["pound_fall"]), 12)
        self.assertEqual(len(GROUND_RESPONSE["turn"]["steps"]), 12)
        self.assertEqual(sorted(GALAXY_MOVES["pound_fall"]), GALAXY_MOVES["pound_fall"])

    def test_without_responses_removes_every_figure_and_keeps_the_rest(self):
        document = add_measured_responses({"player_physics": {"run_speed": 9.0}})
        self.assertEqual(without_responses(document["player_physics"]), {"run_speed": 9.0})


if __name__ == "__main__":
    unittest.main()
