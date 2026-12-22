"""The mirror of a running game takes the time of the belts that the camera starts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from calibrate_retail_routes import LateBelts  # noqa: E402
from mario_rl.env import BatchEnv, NativeError  # noqa: E402


def level():
    vertices = [[-2, 0, -2], [2, 0, -2], [2, 0, 2], [-2, 0, 2]]
    belt = {
        "id": "belt",
        "position": [178.0, 0.0, 0.0],
        "vertices": vertices,
        "triangles": [[0, 2, 1], [0, 3, 2]],
        "motion": {
            "kind": "rotate",
            "axis": [0, 1, 0],
            "speed": 0,
            "path": [[0, 0, 0], [-90, 0, 0]],
            "path_speed": 3.6,
            "activation": {"kind": "beyond", "direction": [1, 0, 0], "offset": 100},
        },
    }
    # A still mesh before the belt: only moving meshes have a clock.
    wall = {"id": "wall", "position": [0, 0, 20], "vertices": vertices, "triangles": [[0, 2, 1], [0, 3, 2]]}
    return {
        "schema_version": 1,
        "id": "belts",
        "name": "Belts",
        "physics_profile": "galaxy",
        "spawn": {"position": [0, 0.55, 0]},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "bounds": {"min": [-200, -50, -50], "max": [200, 50, 50]},
        "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [10, 1, 10]}],
        "meshes": [wall, belt],
    }


class MeshClock(unittest.TestCase):
    def test_the_game_position_gives_the_time_of_every_late_belt(self):
        belts = LateBelts(level())
        self.assertEqual(belts.clocks({}), {})
        self.assertEqual(belts.clocks({"belts": [178.0]}), {"belt": 0.0})
        self.assertAlmostEqual(belts.clocks({"belts": [160.0]})["belt"], 5.0)
        # A piece that starts again counts from there.
        self.assertAlmostEqual(belts.clocks({"belts": [178.0 - 97.2]})["belt"], 2.0)
        self.assertEqual(LateBelts({}).clocks({"belts": [160.0]}), {})

    def test_the_mirror_puts_the_belt_where_the_game_has_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "belts.json"
            path.write_text(json.dumps(level()))
            env = BatchEnv(path, num_envs=1, seed=0)
            env.reset(seed=0)
            place = lambda: env.state(0)["mesh_poses"]["belt"]["position"][0]  # noqa: E731
            env.step(np.zeros((1, 5), np.float32))
            self.assertAlmostEqual(place(), 0.0, places=4)
            env.set_mesh_clock("belt", 5.0)
            self.assertAlmostEqual(place(), -18.0, places=3)
            for mesh in "missing", "wall":
                with self.assertRaises(NativeError):
                    env.set_mesh_clock(mesh, 1.0)
            with self.assertRaises(NativeError):
                env.set_mesh_clock("belt", -1.0)
            env.close()


if __name__ == "__main__":
    unittest.main()
