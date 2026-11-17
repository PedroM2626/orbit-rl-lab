"""BatchEnv.render: native batched camera images, and their agreement with the Python PixelRenderer."""
from pathlib import Path
import sys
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
