"""Free-space swimming proposals must execute actual native collection."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plan_water_course import plan, water_route
from surface_navigation import TriangleQuery, world_geometry
from verify_sequences import verify
from mario_rl.env import _find_library

try:
    READY = _find_library(None).is_file()
except FileNotFoundError:
    READY = False


class WaterNavigation(unittest.TestCase):
    def test_route_can_select_an_accessible_approach_instead_of_a_sealed_pocket(self):
        triangles, _ = world_geometry(
            {
                "platforms": [
                    {"id": "sealed", "position": [0, -2, 0], "size": [3, 3, 3]}
                ]
            },
            "main",
        )
        query = TriangleQuery(triangles, 0.45)
        route = water_route(
            query, [-4, -2, 0], [[0, -2, 0], [0, -2, 3]], [[-8] * 3, [8] * 3]
        )
        np.testing.assert_allclose(route[-1], [0, -2, 3])

    @unittest.skipUnless(READY, "needs a built native library")
    def test_swimming_detours_around_a_wall_and_replays_both_native_pickups(self):
        document = {
            "schema_version": 1,
            "id": "water_detour",
            "name": "Water detour",
            "physics_profile": "sunshine",
            "spawn": {"position": [-4, -2, 0]},
            "bounds": {"min": [-8] * 3, "max": [8] * 3},
            "max_steps": 4000,
            "gravity": {"mode": "uniform", "vector": [0, -36, 0]},
            "platforms": [{"id": "wall", "position": [0, -2, 0], "size": [0.5, 10, 4]}],
            "water": [
                {
                    "id": "pool",
                    "vertices": [[-8, 1, -8], [8, 1, -8], [8, 1, 8], [-8, 1, 8]],
                    "triangles": [[0, 2, 1], [0, 3, 2]],
                    "depth": 20,
                }
            ],
            "variants": [{"id": "main", "goal_star": "goal"}],
            "collectibles": [
                {
                    "id": "red_start",
                    "kind": "red_coin",
                    "position": [-4, -2, 0],
                    "radius": 0.5,
                },
                {
                    "id": "red_far",
                    "kind": "red_coin",
                    "position": [4, -2, 0],
                    "radius": 0.5,
                },
                {
                    "id": "goal",
                    "kind": "star",
                    "position": [4, -2, 3],
                    "radius": 0.9,
                    "requires": {"red_coins": 2},
                    "spawn": {"trigger": "requirements", "at": "authored"},
                },
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            level, sequence = (
                Path(folder) / "level.json",
                Path(folder) / "sequence.json",
            )
            level.write_text(json.dumps(document))
            state = plan(level, "main", sequence, max_steps=3500)
            self.assertTrue(state["success"])
            self.assertEqual(state["red_coins"], 2)
            replay = verify(sequence, 8)
            self.assertEqual(replay["successes"], 8)
            self.assertTrue(replay["expected_steps_match"])


if __name__ == "__main__":
    unittest.main()
