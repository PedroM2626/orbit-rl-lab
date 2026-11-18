"""Planner safety: keep stable prefixes and separate heuristic guides from RL tasks."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from course_skeleton import components, guided_document

try:
    from search_route import search_staged
    from mario_rl.env import _find_library

    READY = _find_library(None).is_file()
except (ImportError, FileNotFoundError):
    READY = False


@unittest.skipUnless(READY, "needs Gymnasium and a built native library")
class GroundedSearch(unittest.TestCase):
    def test_no_grounded_candidate_returns_a_resumable_empty_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "level.json"
            level = {
                "schema_version": 1,
                "id": "air",
                "name": "Air",
                "spawn": {"position": [0, 20, 0]},
                "bounds": {"min": [-200, -200, -200], "max": [200, 200, 200]},
                "variants": [{"id": "v", "goal_star": "star"}],
                "collectibles": [
                    {"id": "star", "kind": "star", "position": [100, 0, 0]}
                ],
            }
            path.write_text(json.dumps(level))
            result = search_staged(
                path,
                "v",
                population=8,
                generations=1,
                segment=2,
                hold=1,
                settle=2,
                max_stages=1,
                require_grounded=True,
                preset="platformer54",
                log=lambda *_: None,
            )
            self.assertFalse(result["found"])
            self.assertEqual(result["stop_reason"], "no_surviving_grounded_extension")
            self.assertEqual(result["prefix"], [])
            self.assertEqual(result["preset"], "platformer54")
            self.assertEqual(result["hold"], 1)
            level["platforms"] = [
                {"id": "ground", "position": [0, -0.5, 0], "size": [100, 1, 100]}
            ]
            level["spawn"]["position"] = [0, 0.45, 0]
            path.write_text(json.dumps(level))
            result = search_staged(
                path,
                "v",
                population=32,
                generations=1,
                segment=2,
                hold=1,
                settle=2,
                max_stages=1,
                require_grounded=True,
                preset="platformer54",
                log=lambda *_: None,
            )
            self.assertEqual(len(result["prefix"]), 4)
            self.assertEqual(result["prefix"][-2:], [0, 0])


class GeometryGuide(unittest.TestCase):
    def test_components_weld_vertices_and_exclude_dangerous_triangles(self):
        m = {
            "vertices": [
                [0, 0, 0],
                [0, 0, 2],
                [2, 0, 0],
                [2, 0, 0],
                [0, 0, 2],
                [2, 0, 2],
                [10, 0, 0],
                [10, 0, 2],
                [12, 0, 0],
            ],
            "triangles": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
            "surfaces": ["normal", "normal", "SURFACE_DEATH_PLANE"],
        }
        self.assertEqual(len(components(m)), 1)
        self.assertEqual(len(components(m)[0]), 4)
        with self.assertRaises(ValueError):
            components({**m, "rotation": [0, 1, 0]})

    def test_guide_keeps_original_unchanged_and_identifies_its_source(self):
        level = {
            "spawn": {"position": [0, 0.45, 0]},
            "variants": [{"id": "v", "goal_star": "star"}],
            "collectibles": [{"id": "star", "position": [15, 0.45, 0]}],
            "meshes": [
                {
                    "position": [5, 0, 0],
                    "vertices": [[0, 0, -1], [0, 0, 1], [2, 0, -1]],
                    "triangles": [[0, 1, 2]],
                }
            ],
        }
        original = deepcopy(level)
        guided = guided_document(level, "v")
        self.assertEqual(level, original)
        self.assertEqual(len(guided["variants"][0]["reward"]["route"]["points"]), 3)
        self.assertEqual(
            guided["provenance"]["search_guide"]["kind"], "geometry_centres_linear_axis"
        )
        self.assertEqual(
            len(guided["provenance"]["search_guide"]["source_semantic_sha256"]), 64
        )


if __name__ == "__main__":
    unittest.main()
