"""Reference raster checks plus actual CUDA parity when the optional GPU exists."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from mario_rl.gpu_raster import TorchRasterizer
    from mario_rl.pixels import PixelRenderer, SKY


@unittest.skipUnless(TORCH, "needs optional PyTorch")
class RasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def scene(self):
        # Cross the near plane, overlap another triangle and include a degenerate one.
        return np.array(
            [
                [[-1, -1, 2], [1, -1, 2], [0, 1, 2]],
                [[-0.4, -0.4, 0.05], [0.4, -0.4, 1], [0, 0.4, 1]],
                [[0, 0, 1], [0, 0, 1], [0, 0, 1]],
            ]
        ), np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_depth_clipping_and_chunk_boundaries_match_numpy(self):
        triangles, colors = self.scene()
        renderer = PixelRenderer(
            ROOT / "levels/tutorial.json", size=(24, 32), backend="numpy"
        )
        image = np.broadcast_to(SKY, (24, 32, 3)).copy()
        depth = np.full((24, 32), np.inf)
        for tri, color in zip(triangles, colors):
            for part in renderer._clip_near(tri, 0.15):
                renderer._draw(part, color, image, depth)
        expected = np.clip(image * 255, 0, 255).astype(np.uint8)
        for chunk in [1, 2, 128]:
            result = TorchRasterizer("cpu", triangle_chunk=chunk).render(
                triangles, colors, 32, 24, renderer.focal, renderer.far
            )
            self.assertLess(
                np.abs(result.astype(int) - expected.astype(int)).mean(), 0.1
            )
        result = TorchRasterizer("cpu").render(
            triangles[::-1].copy(),
            colors[::-1].copy(),
            32,
            24,
            renderer.focal,
            renderer.far,
        )
        self.assertLess(np.abs(result.astype(int) - expected.astype(int)).mean(), 0.1)

    def test_ties_keep_first_color_and_budget_rejects_large_allocations(self):
        tri = np.array([[[-1, -1, 2], [1, -1, 2], [0, 1, 2]]] * 2)
        renderer = TorchRasterizer("cpu", triangle_chunk=1, max_pairs=1024)
        frame = renderer.render(
            tri, np.array([[1, 0, 0], [0, 1, 0]]), 16, 16, 1.0, 60.0
        )
        self.assertGreater(int(frame[8, 8, 0]), int(frame[8, 8, 1]))
        with self.assertRaises(ValueError):
            renderer.render(tri, np.ones((2, 3)), 33, 33, 1.0, 60.0)
        empty = renderer.render(
            np.empty((0, 3, 3)), np.empty((0, 3)), 16, 16, 1.0, 60.0
        )
        np.testing.assert_array_equal(empty[0, 0], (SKY * 255).astype(np.uint8))

    def test_ragged_batches_match_serial_across_frame_and_triangle_boundaries(self):
        triangles, colors = self.scene()
        scenes = [triangles, triangles[:1], np.empty((0, 3, 3)), triangles[::-1].copy()]
        shades = [colors, colors[:1], np.empty((0, 3)), colors[::-1].copy()]
        expected = np.stack([TorchRasterizer("cpu", triangle_chunk=1).render(t, c, 32, 24, 1.0, 60.0) for t, c in zip(scenes, shades)])
        for budget in (32 * 24, 32 * 24 * 2, 1 << 20):
            for chunk in (1, 128):
                raster = TorchRasterizer("cpu", max_pairs=budget, triangle_chunk=chunk)
                batch = raster.render_batch(scenes, shades, 32, 24, 1.0, 60.0)
                np.testing.assert_array_equal(batch, expected)
                tensor = raster.render_batch(scenes, shades, 32, 24, 1.0, 60.0, return_tensor=True)
                self.assertEqual(tensor.dtype, torch.uint8)
                self.assertEqual(tensor.device.type, "cpu")
                np.testing.assert_array_equal(tensor.numpy(), expected)
        self.assertEqual(raster.render_batch([], [], 32, 24, 1.0, 60.0).shape, (0, 24, 32, 3))
        with self.assertRaises(ValueError):
            raster.render_batch(scenes, shades[:-1], 32, 24, 1.0, 60.0)
        with self.assertRaises(ValueError):
            raster.render_batch([triangles * float("nan")], [colors], 32, 24, 1.0, 60.0)
        with self.assertRaises(ValueError):
            TorchRasterizer("cpu", max_pairs=32).render_batch([], [], 32, 24, 1.0, 60.0)

    @unittest.skipUnless(TORCH and torch.cuda.is_available(), "needs CUDA")
    def test_actual_cuda_matches_reference_and_pixel_renderer_uses_it(self):
        triangles, colors = self.scene()
        cpu = TorchRasterizer("cpu").render(triangles, colors, 32, 24, 1.0, 60.0)
        gpu = TorchRasterizer("cuda").render(triangles, colors, 32, 24, 1.0, 60.0)
        self.assertLess(np.abs(cpu.astype(int) - gpu.astype(int)).mean(), 0.1)
        state = {"position": [0, 0.45, 0], "facing": [0, 0, 1], "up": [0, 1, 0]}
        cuda = PixelRenderer(
            ROOT / "levels/tutorial.json", size=(32, 32), backend="cuda"
        )
        numpy = PixelRenderer(
            ROOT / "levels/tutorial.json", size=(32, 32), backend="numpy"
        )
        self.assertEqual(cuda.backend, "cuda")
        self.assertLess(
            np.abs(
                cuda.render(state).astype(int) - numpy.render(state).astype(int)
            ).mean(),
            1.0,
        )
        states = [state, {"position": [2, 2, 0], "facing": [0, 0, -1], "up": [0, 1, 0]}, {"position": [5, 3, 0], "facing": [0, 0, 1], "up": [1, 0, 0]}]
        expected = np.stack([cuda.render(s) for s in states])
        np.testing.assert_array_equal(cuda.render_batch(states), expected)
        batch = TorchRasterizer("cuda", max_pairs=32 * 24 * 2).render_batch([triangles] * 3, [colors] * 3, 32, 24, 1.0, 60.0, return_tensor=True)
        self.assertEqual(batch.device.type, "cuda")
        for result in batch.cpu().numpy():
            np.testing.assert_array_equal(result, gpu)
        np.testing.assert_array_equal(numpy.render_batch(states), np.stack([numpy.render(s) for s in states]))


if __name__ == "__main__":
    unittest.main()
