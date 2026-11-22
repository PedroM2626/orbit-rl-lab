"""Appearance shifts preserve physics, episode boundaries and saved frame history."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl.observation_randomization import PixelRandomizer, VisualRandomization

try:
    from mario_rl import MarioEnv
    from mario_rl.pixels import PixelObservation
    from mario_rl.rl_task import RLTask, TaskConfig
    from mario_rl.env import _find_library

    READY = _find_library(None).is_file()
except (ImportError, FileNotFoundError):
    READY = False

LEVEL = {
    "schema_version": 1,
    "id": "visual",
    "name": "Visual test",
    "physics_profile": "galaxy",
    "spawn": {"position": [0, 0.45, 0]},
    "bounds": {"min": [-30, -10, -30], "max": [30, 30, 30]},
    "default_variant": "main",
    "variants": [{"id": "main", "goal_star": "star", "max_steps": 120}],
    "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}],
    "collectibles": [{"id": "star", "kind": "star", "position": [0, 0.5, 5]}],
}


class VisualRandomizationTests(unittest.TestCase):
    def test_seeded_appearance_is_not_an_in_place_state_or_image_change(self):
        image = np.full((2, 3, 12, 12), 120, dtype=np.uint8)
        before = image.copy()
        a, b = (PixelRandomizer(2, 3, seed=7) for _ in range(2))
        self.assertTrue(np.array_equal(a.apply(image), b.apply(image)))
        self.assertTrue(np.array_equal(before, image))
        old = a.brightness.copy(), a.contrast.copy(), a.bias.copy()
        a.reset(np.array([True, False]))
        for previous, current in zip(old, (a.brightness, a.contrast, a.bias)):
            self.assertTrue(np.array_equal(previous[1], current[1]))
            self.assertFalse(np.array_equal(previous[0], current[0]))
        identity = PixelRandomizer(2, 3, VisualRandomization(0, 0, 0, 0))
        self.assertTrue(np.array_equal(identity.apply(image), image))
        for kwargs in (
            {"brightness": 2},
            {"noise_std": float("nan")},
            {"contrast": -0.1},
        ):
            with self.assertRaises(ValueError):
                VisualRandomization(**kwargs)

    @unittest.skipUnless(READY, "needs native rendering and Gymnasium")
    def test_new_frames_are_augmented_once_and_reset_repeats_the_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(LEVEL))
            with PixelObservation(
                MarioEnv(path),
                size=(32, 32),
                stack=3,
                grayscale=True,
                keep_vector=True,
                visual_randomization=True,
            ) as env:
                first, _ = env.reset(seed=7)
                pixels = first["pixels"].copy()
                self.assertTrue(np.array_equal(pixels[0], pixels[1]))
                following, *_ = env.step(np.zeros(5, dtype=np.float32))
                self.assertTrue(np.array_equal(following["pixels"][:2], pixels[1:]))
                repeated, _ = env.reset(seed=7)
                self.assertTrue(np.array_equal(repeated["pixels"], pixels))

    @unittest.skipUnless(READY, "needs native rendering and Gymnasium")
    def test_randomized_successor_is_saved_before_episode_and_stack_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "level.json"
            source.write_text(json.dumps(LEVEL))
            c = TaskConfig(
                num_envs=2,
                observation="pixels",
                visual_randomization=True,
                size=32,
                stack=3,
                start_fraction=1,
            )
            with RLTask(source, root / "task", c, {"idle_steps": 1}) as task:
                previous = task.observation.copy()
                _, _, successor, term, trunc, _ = task.step(np.zeros(2, dtype=int))
                self.assertTrue(trunc.all())
                self.assertFalse(term.any())
                self.assertTrue(np.array_equal(successor[:, :2], previous[:, 1:]))
                self.assertTrue(
                    np.array_equal(task.observation[:, 0], task.observation[:, 1])
                )
                self.assertFalse(
                    np.array_equal(successor[:, -1], task.observation[:, -1])
                )


if __name__ == "__main__":
    unittest.main()
