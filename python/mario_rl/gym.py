"""Optional Gymnasium single-environment adapter."""

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:
    raise ImportError(
        "Install the Gymnasium adapter with: pip install -e 'python[gym]'"
    ) from exc

from .env import BatchEnv


class MarioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, level, variant="", seed=0, *, library=None, extended_actions=False,
        character=None, secondary_nozzle=None,
    ):
        super().__init__()
        self.native = BatchEnv(
            level, variant=variant, seed=seed, library=library,
            character=character, secondary_nozzle=secondary_nozzle,
        )
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.native.obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            -1.0,
            1.0,
            (8 if extended_actions else self.native.action_dim,),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        actual_seed = (
            seed if seed is not None else int(self.np_random.integers(0, 2**63))
        )
        observations, info = self.native.reset(seed=actual_seed)
        return observations[0].copy(), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(f"action must have shape {self.action_space.shape}")
        observations, rewards, terminated, truncated, info = self.native.step(
            action[None, :]
        )
        return (
            observations[0].copy(),
            float(rewards[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            info,
        )

    def close(self):
        self.native.close()
