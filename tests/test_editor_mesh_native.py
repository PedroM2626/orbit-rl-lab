"""Author a mesh with the editor's JS, then collide with it in the native core."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library


class EditorMeshNativeTests(unittest.TestCase):
    def test_extruded_scaled_geometry_survives_json_and_supports_the_player(self):
        if not shutil.which("node"):
            self.skipTest("Node is needed to execute the editor authoring helpers")
        try:
            library = _find_library(None)
        except FileNotFoundError:
            self.skipTest("Build the native library")
        code = """
import {meshPrimitive,meshExtrude,meshScale} from './editor/mesh_authoring.mjs';
const mesh=meshPrimitive('box','edited',[6,2,0]);
meshExtrude(mesh,10,1);meshScale(mesh,[1.5,2,1]);
console.log(JSON.stringify(mesh));
"""
        mesh = json.loads(
            subprocess.check_output(
                ["node", "--input-type=module", "-e", code], cwd=ROOT, text=True
            )
        )
        document = {
            "schema_version": 1,
            "id": "editor_mesh_collision",
            "name": "Authored mesh collision check",
            "spawn": {"position": [5, 8, 0]},
            "bounds": {"min": [-30, -20, -30], "max": [30, 30, 30]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [30, 1, 30]}
            ],
            "meshes": [mesh],
        }
        with tempfile.TemporaryDirectory() as folder:
            level = Path(folder) / "authored.json"
            level.write_text(json.dumps(document), encoding="utf8")
            with BatchEnv(level, library=library) as env:
                if hasattr(env._lib, "mrl_raycast"):
                    rays = np.array([[[5, 10, 0, 0, -1, 0]]], dtype=np.float32)
                    np.testing.assert_allclose(env.raycast(rays), [[4]], atol=1e-4)
                for _ in range(180):
                    env.step(np.zeros((1, 5), dtype=np.float32))
                state = env.state()
                self.assertTrue(state["grounded"])
                self.assertAlmostEqual(state["position"][1], 6.45, places=3)
                self.assertFalse(state["success"])


if __name__ == "__main__":
    unittest.main()
