"""BatchEnv.render: native batched camera images, and their agreement with the Python PixelRenderer."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
    from mario_rl import BatchEnv
    from mario_rl.pixels import PixelRenderer
    with BatchEnv(ROOT / "levels" / "tutorial.json") as probe:
        READY = hasattr(probe._lib, "mrl_render")
except Exception:  # NumPy or the native library are optional
    READY = False

LEVEL = ROOT / "levels" / "tutorial.json"


@unittest.skipUnless(READY, "needs NumPy and a native library with mrl_render")
class NativeBatchRenderTests(unittest.TestCase):
    def test_prominence_phases_render_the_runtime_body_and_restore_the_actor_clock(self):
        document = {"schema_version":1,"id":"lava_render","name":"Lava render",
                    "spawn":{"position":[0,.45,6]}, "bounds":{"min":[-50,-50,-50],"max":[50,50,50]},
                    "platforms":[{"id":"floor","position":[0,-.5,0],"size":[50,1,50]}],
                    "hazards":[{"id":"lava","kind":"lava_prominence","position":[-2,2,0],
                                "lava_prominence":{"path":[[-2,2,0],[2,2,0]],"unit_scale":.01,"wait_frames":0}}]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"level.json"
            path.write_text(json.dumps(document))
            renderer=PixelRenderer(path,size=(64,64))
            with BatchEnv(path) as env:
                seen=set()
                count=0
                for target in (0,46,47,54,60,75):
                    for _ in range(target-count): env.step(np.zeros((1,5),np.float32))
                    count=target
                    state=env.state()
                    seen.add(state["lava_prominences"]["lava"]["visible"])
                    native=env.render(64,64,3)[0].astype(int)
                    reference=renderer.render(state).astype(int)
                    self.assertLess(np.abs(native-reference).mean(),1)
                    with env.snapshot() as saved:
                        env.step(np.zeros((1,5),np.float32))
                        successor=env.state()
                        env.restore(saved)
                        self.assertEqual(env.state(),state)
                        env.step(np.zeros((1,5),np.float32))
                        self.assertEqual(env.state(),successor)
                        env.restore(saved)
                self.assertEqual(seen,{False,True})

    def test_shrinking_collision_mesh_matches_python_frames_and_restores_its_scale(self):
        document = {"schema_version": 1, "id": "shrink_render", "name": "Shrink render",
                    "spawn": {"position": [0, 0.45, 0]},
                    "bounds": {"min": [-50, -50, -50], "max": [50, 50, 50]},
                    "meshes": [{"id": "tile", "vertices": [[-5, 0, -5], [5, 0, 5], [5, 0, -5], [-5, 0, 5]],
                                "triangles": [[0, 1, 2], [0, 3, 1]], "collapse": {"seconds": 2, "shrink_to": 0.3}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(document))
            renderer = PixelRenderer(path, size=(64, 64))
            with BatchEnv(path) as env:
                for count in (0, 30, 45):
                    for _ in range(count):
                        env.step(np.zeros((1, 5), np.float32))
                    native = env.render(64, 64, 3)[0].astype(int)
                    reference = renderer.render(env.state()).astype(int)
                    self.assertLess(np.abs(native-reference).mean(), 1.0)
                    if count == 30:
                        before = env.state()
                        self.assertLess(before["mesh_poses"]["tile"]["scale"][0], 0.7)
                        with env.snapshot() as saved:
                            env.step(np.zeros((1, 5), np.float32))
                            env.restore(saved)
                            self.assertEqual(env.state(), before)
                self.assertIn("tile", env.state()["collapsed_meshes"])

    def test_shapes_channels_and_buffer_reuse(self):
        with BatchEnv(LEVEL, variant="segment_landing", num_envs=5) as env:
            gray = env.render(32, 40, 1)
            self.assertEqual(gray.shape, (5, 40, 32, 1))
            self.assertEqual(gray.dtype, np.uint8)
            rgb = env.render(32, 40, 3)
            self.assertEqual(rgb.shape, (5, 40, 32, 3))
            again = env.render(32, 40, 3, out=rgb)
            self.assertIs(again, rgb)
            with self.assertRaises(Exception):
                env.render(32, 32, 2)

    def test_matches_the_python_renderer(self):
        with BatchEnv(LEVEL, variant="segment_landing") as env:
            action = np.zeros((1, 5), dtype=np.float32)
            action[0, 1] = 1.0
            for _ in range(15):
                env.step(action)
            native = env.render(64, 64, 3)[0].astype(int)
            python = PixelRenderer(LEVEL, "segment_landing", size=(64, 64)).render(env.state(0)).astype(int)
        self.assertLess(np.abs(native - python).mean(), 1.0)

    def test_frames_change_with_the_simulation(self):
        with BatchEnv(LEVEL, variant="segment_landing", num_envs=2) as env:
            first = env.render(48, 48, 1).copy()
            actions = np.zeros((2, 5), dtype=np.float32)
            actions[1, 1] = 1.0  # only the second environment moves
            for _ in range(20):
                env.step(actions)
            second = env.render(48, 48, 1)
            self.assertFalse(np.array_equal(first[1], second[1]))


if __name__ == "__main__":
    unittest.main()
