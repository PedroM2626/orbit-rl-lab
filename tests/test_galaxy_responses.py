"""The imported Galaxy courses carry exactly the measured responses of tools/galaxy_responses.py."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from galaxy_responses import COURSE_RESPONSES, GALAXY_CRAWL_SPEED, GALAXY_MOVES, GROUND_RESPONSE, add_measured_responses, without_responses
from galaxy_apply_responses import LEVELS
from dolphin_scenario_compare import action
from mario_rl import BatchEnv
from mario_rl.env import _find_library


class GalaxyResponses(unittest.TestCase):
    def test_camera_heading_rotates_stick_but_leaves_buttons_unchanged(self):
        self.assertEqual(action(["w", "jump"]).tolist(), [0, -1, 1, 0, 0])
        self.assertEqual(action(["w", "d", "spin"], heading=(1, 0)).tolist(), [1, 1, 0, 0, 1])
        self.assertEqual(action(["s", "a", "crouch"], heading=(1, 0)).tolist(), [-1, -1, 0, 1, 0])
        self.assertEqual(action(["a", "d", "w", "s"], heading=(1, 0)).tolist(), [0, 0, 0, 0, 0])

    @unittest.skipUnless(_find_library(None).is_file(), "needs a built native library")
    def test_crawl_horizontal_steps_match_both_games(self):
        report = json.loads((ROOT / "benchmarks/galaxy_crawl_20261205.json").read_text(encoding="utf-8"))
        level = add_measured_responses({
            "schema_version": 1, "id": "crawl", "name": "Crawl on a flat floor", "physics_profile": "galaxy",
            "spawn": {"position": [0, 0.45, 0], "yaw": 0},
            "bounds": {"min": [-50, -50, -50], "max": [50, 50, 50]},
            "gravity": {"mode": "uniform", "vector": [0, -28, 0]},
            "platforms": [{"id": "floor", "shape": "box", "position": [0, -0.5, 0], "size": [40, 1, 40]}],
        })
        level["player_physics"]["ground_response"]["galaxy_crawl_speed"] = GALAXY_CRAWL_SPEED
        with TemporaryDirectory() as directory:
            path = Path(directory) / "crawl.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=1) as env:
                for scene, capture in report["scenes"].items():
                    env.reset(0)
                    last = np.asarray(env.state()["position"])[[0, 2]]
                    for i, sample in enumerate(capture["samples"]):
                        env.step(action(sample["keys"])[None])
                        state = env.state()
                        current = np.asarray(state["position"])[[0, 2]]
                        with self.subTest(scene=scene, control=i):
                            self.assertEqual(state["grounded"], sample["grounded"])
                            self.assertAlmostEqual(100 * np.linalg.norm(current - last), sample["distance_cm"], delta=0.025)
                        last = current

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
