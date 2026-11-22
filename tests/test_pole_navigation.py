"""Native pole reachability, without adding artificial standing surfaces."""

import contextlib
import io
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
from plan_course import plan
from pole_navigation import PoleSurfaceGraph
from surface_navigation import world_geometry
from verify_sequences import saved_controls

try:
    NATIVE_READY = _find_library(None).is_file()
except FileNotFoundError:
    NATIVE_READY = False


def pole_course():
    return {
        "schema_version": 1,
        "id": "pole-course",
        "name": "Climb then jump",
        "spawn": {"position": [-3, 0.45, 0]},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "bounds": {"min": [-15, -5, -15], "max": [15, 20, 15]},
        "platforms": [
            {"id": "lower", "position": [-2, -0.5, 0], "size": [12, 1, 8]},
            {"id": "upper", "position": [7, 8.5, 0], "size": [6, 1, 8]},
        ],
        "poles": [{"id": "pole", "position": [2, 0, 0], "height": 9}],
        "collectibles": [{"id": "goal", "kind": "star", "position": [8, 9.5, 0]}],
        "variants": [{"id": "main", "goal_star": "goal"}],
    }


class PoleGeometry(unittest.TestCase):
    def test_a_solid_cap_prevents_a_vertical_climb_proposal(self):
        document = pole_course()
        document["platforms"].append(
            {"id": "cap", "position": [2, 5, 0], "size": [5, 0.5, 8]}
        )
        triangles, safe = world_geometry(document, "main")
        graph = PoleSurfaceGraph(triangles, safe, cell=1, poles=document["poles"])
        with self.assertRaisesRegex(ValueError, "No geometric route"):
            graph.route(
                document["spawn"]["position"], document["collectibles"][0]["position"]
            )


@unittest.skipUnless(NATIVE_READY, "needs the built native simulator")
class NativePoleTraversal(unittest.TestCase):
    def test_native_mount_climb_and_exit_replay_from_spawn(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            level, output = root / "pole.json", root / "controls.json"
            level.write_text(json.dumps(pole_course()))
            with self.assertRaisesRegex(ValueError, "No collision-clear route"):
                plan(level, "main", output, cell=1, max_hops=30)
            state = plan(level, "main", output, cell=1, max_hops=30, poles=True)
            self.assertTrue(state["success"])
            record = json.loads(output.read_text())
            climbs = [
                entry for entry in record["search_log"] if entry.get("bound_pole")
            ]
            self.assertTrue(climbs)
            self.assertGreater(climbs[0]["climbed_to"] - climbs[0]["climbed_from"], 4)
            with BatchEnv(level, variant="main", num_envs=8) as env:
                bound = np.zeros(8, bool)
                high = np.zeros(8, bool)
                for control in saved_controls(record):
                    env.step(np.repeat(control[None, :], 8, axis=0))
                    for index in range(8):
                        live = env.state(index)
                        bound[index] |= live.get("pole") == "pole"
                        high[index] |= (
                            live.get("pole") == "pole" and live["position"][1] > 7.8
                        )
                self.assertTrue(bound.all() and high.all())
                for index in range(8):
                    replay = env.state(index)
                    self.assertTrue(replay["success"])
                    self.assertEqual(replay["steps"], record["steps"])


if __name__ == "__main__":
    unittest.main()
