"""Parity and capacity-growth tests for native `mrl_scene` + CUDA `GpuBatchRenderer`."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.gpu_scene import GpuBatchRenderer  # noqa: E402


def _has_cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_has_cuda(), "CUDA is required for GpuBatchRenderer tests")
class GpuSceneTests(unittest.TestCase):
    def _assert_matches_native(self, level: str, variant: str, *, num_envs: int = 4, channels: int = 3):
        with BatchEnv(ROOT / level, variant=variant, num_envs=num_envs, seed=7) as env:
            actions = np.zeros((num_envs, env.action_dim), dtype=np.float32)
            actions[:, 1] = 1.0
            for _ in range(5):
                env.step(actions)
            native = env.render(64, 64, channels)  # (N, H, W, C)
            renderer = GpuBatchRenderer(env, size=64, channels=channels, initial_capacity=32)
            gpu_nchw = renderer.render().cpu().numpy()
            gpu_nhwc = np.transpose(gpu_nchw, (0, 2, 3, 1))
            self.assertEqual(native.shape, gpu_nhwc.shape)
            diff = np.abs(native.astype(np.int16) - gpu_nhwc.astype(np.int16))
            close_rate = float((diff <= 2).all(axis=-1).mean())
            self.assertGreater(
                close_rate,
                0.985,
                f"{level} ({variant}, c={channels}): only {close_rate:.4f} pixels within +-2",
            )
            self.assertGreater(renderer.capacity, 0)

    def test_parity_tutorial_rgb_and_gray(self):
        self._assert_matches_native("levels/tutorial.json", "segment_landing", channels=3)
        self._assert_matches_native("levels/tutorial.json", "segment_landing", channels=1)

    def test_parity_sm64_and_sunshine_levels(self):
        self._assert_matches_native("levels/tick_tock_clock.json", "", channels=1)
        self._assert_matches_native("levels/sweet_sweet.json", "", channels=3)
        if (ROOT / "levels/sunshine_ricco0_main.json").is_file():
            self._assert_matches_native("levels/sunshine_ricco0_main.json", "main", channels=1)

    def test_avatar_visuals_flag_adds_visible_facing_marker(self):
        base = json.loads((ROOT / "levels/tutorial.json").read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory() as tmp:
            plain_path = Path(tmp) / "plain.json"
            vis_path = Path(tmp) / "vis.json"
            base_plain = dict(base)
            base_plain.pop("avatar_visuals", None)
            base_vis = dict(base)
            base_vis["avatar_visuals"] = True
            plain_path.write_text(json.dumps(base_plain), encoding="utf-8")
            vis_path.write_text(json.dumps(base_vis), encoding="utf-8")
            with (
                BatchEnv(plain_path, variant="segment_landing", num_envs=2, seed=0) as e_plain,
                BatchEnv(vis_path, variant="segment_landing", num_envs=2, seed=0) as e_vis,
            ):
                act = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float32)
                for _ in range(5):
                    e_plain.step(act)
                    e_vis.step(act)
                img_plain = e_plain.render(64, 64, 3)
                img_vis = e_vis.render(64, 64, 3)
                self.assertFalse(np.array_equal(img_plain, img_vis))
                gpu_plain = GpuBatchRenderer(e_plain, size=64, channels=3).render().cpu().numpy()
                gpu_vis = GpuBatchRenderer(e_vis, size=64, channels=3).render().cpu().numpy()
                self.assertFalse(np.array_equal(gpu_plain, gpu_vis))

    def test_rl_task_avatar_visuals_opt_in_and_cuda_backend(self):
        from mario_rl.rl_task import RLTask, TaskConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                RLTask(
                    ROOT / "levels/sweet_sweet.json",
                    root / "plain",
                    TaskConfig(num_envs=2, observation="pixels", size=64, stack=2, pixel_backend="cuda"),
                ) as t_plain,
                RLTask(
                    ROOT / "levels/sweet_sweet.json",
                    root / "vis",
                    TaskConfig(
                        num_envs=2,
                        observation="pixels",
                        size=64,
                        stack=2,
                        pixel_backend="cuda",
                        avatar_visuals=True,
                    ),
                ) as t_vis,
            ):
                self.assertNotIn("avatar_visuals", t_plain.signature["task"])
                self.assertTrue(t_vis.signature["task"]["avatar_visuals"])
                self.assertIsNotNone(t_plain.gpu_scene)
                self.assertIsNotNone(t_vis.gpu_scene)
                for _ in range(5):
                    t_plain.step(np.array([1, 1]))
                    t_vis.step(np.array([1, 1]))
                self.assertFalse(np.array_equal(t_plain.observation, t_vis.observation))


if __name__ == "__main__":
    unittest.main()
