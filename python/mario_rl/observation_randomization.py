"""Seeded visual domain randomization, applied before stacking new frames.

This changes the camera sensor appearance, never physics, rewards or geometry.
Per-episode parameters remain fixed until that environment actually resets.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VisualRandomization:
    brightness: float = 0.2
    contrast: float = 0.2
    color_bias: float = 12.0
    noise_std: float = 2.0

    def __post_init__(self):
        values = (self.brightness, self.contrast, self.color_bias, self.noise_std)
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError(
                "Visual randomization scales must be finite and nonnegative"
            )
        if (
            self.brightness > 1
            or self.contrast > 1
            or self.color_bias > 255
            or self.noise_std > 255
        ):
            raise ValueError("Brightness/contrast must be <=1 and pixel scales <=255")


class PixelRandomizer:
    def __init__(self, num_envs, channels, config=None, *, seed=0):
        if type(num_envs) is not int or num_envs < 1 or channels not in (1, 3):
            raise ValueError("Choose a positive batch and one or three channels")
        self.config = config or VisualRandomization()
        self.num_envs, self.channels = num_envs, channels
        self.rng = np.random.default_rng(seed)
        self.brightness = np.ones((num_envs, 1, 1, 1), dtype=np.float32)
        self.contrast = self.brightness.copy()
        self.bias = np.zeros((num_envs, channels, 1, 1), dtype=np.float32)
        self.reset()

    def reset(self, mask=None):
        if mask is None:
            mask = np.ones(self.num_envs, dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != (self.num_envs,) or mask.dtype != np.bool_:
            raise ValueError("Reset mask must have one boolean per environment")
        count = int(mask.sum())
        c = self.config
        self.brightness[mask] = self.rng.uniform(
            1 - c.brightness, 1 + c.brightness, (count, 1, 1, 1)
        )
        self.contrast[mask] = self.rng.uniform(
            1 - c.contrast, 1 + c.contrast, (count, 1, 1, 1)
        )
        self.bias[mask] = self.rng.uniform(
            -c.color_bias, c.color_bias, (count, self.channels, 1, 1)
        )

    def apply(self, frames):
        frames = np.asarray(frames)
        if (
            frames.ndim != 4
            or frames.shape[:2] != (self.num_envs, self.channels)
            or frames.dtype != np.uint8
        ):
            raise ValueError(
                "Randomized frames must be uint8 (batch, channels, height, width)"
            )
        image = (
            (frames.astype(np.float32) - 127.5) * self.contrast + 127.5
        ) * self.brightness + self.bias
        if self.config.noise_std:
            image += self.rng.normal(0, self.config.noise_std, frames.shape).astype(
                np.float32
            )
        return np.rint(image).clip(0, 255).astype(np.uint8)
