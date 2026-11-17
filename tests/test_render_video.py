"""Video renderer helpers (geometry and the demo controller; no ffmpeg or matplotlib needed)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    import numpy as np
    import render_video
except ImportError:  # NumPy is optional
    np = None


@unittest.skipIf(np is None, "numpy is not installed")
class RenderHelperTests(unittest.TestCase):
    def test_rodrigues_rotates_about_the_axis(self):
        rotated = render_video.rodrigues(np.array([[1.0, 0.0, 0.0]]), [0, 1, 0], np.pi / 2)
        self.assertTrue(np.allclose(rotated, [[0.0, 0.0, -1.0]], atol=1e-9))

    def test_octahedron_has_eight_triangles_around_the_center(self):
        polys, colors = render_video.octahedron([1, 2, 3], 0.5, (1, 0, 0))
        self.assertEqual((len(polys), len(colors)), (8, 8))
        self.assertTrue(np.allclose(np.mean([p.mean(axis=0) for p in polys], axis=0)[[0, 2]], [1, 3], atol=1e-9))

    def test_demo_patrols_and_jumps_only_when_grounded(self):
        demo = render_video.Demo("galaxy", z_min=-2.0, z_max=2.0)
        state = {"position": [0.0, 0.0, 0.0], "grounded": True}
        self.assertTrue(np.all(demo.action(3, state) == 0))  # settling
        first = demo.action(20, state)
        self.assertEqual(first[1], -1.0)
        self.assertEqual(first[2], 1.0)  # a grounded demo jumps
        state["position"] = [0.0, 0.0, -3.0]
        self.assertEqual(demo.action(30, state)[1], 1.0)  # turned around at the end of the patrol


if __name__ == "__main__":
    unittest.main()
