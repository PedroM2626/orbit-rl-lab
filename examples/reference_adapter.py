"""Present the optional single-world SM64 controller through the batch contract.

Observation layouts and action coordinates differ between the two backends.
The SM64 adapter is deliberately one environment per process.
"""

from pathlib import Path

import numpy as np

from mario_rl import BatchEnv

OBSERVATION_LAYOUTS = {"rust": "rust_mrl_v1", "sm64": "sm64_reference_v1"}
DEFAULT_ROM = "roms/baserom.us.z64"


class ReferenceBatchEnv:
    def __init__(self, level, variant="", num_envs=1, seed=0, *, rom=DEFAULT_ROM, library=None):
        if num_envs != 1:
            raise ValueError("The sm64 backend requires --num-envs 1: libsm64 has one global world per process")
        from mario_rl.reference import SM64ReferenceEnv

        self.level = Path(level).resolve()
        self.variant = variant
        self.num_envs = 1
        self._env = SM64ReferenceEnv(self.level, rom, variant=variant, library=library)
        self.obs_dim = int(self._env.observation_space.shape[0])
        self.action_dim = int(self._env.action_space.shape[0])
        self.observations = np.empty((1, self.obs_dim), dtype=np.float32)
        self.rewards = np.zeros(1, dtype=np.float32)
        self.terminated = np.zeros(1, dtype=bool)
        self.truncated = np.zeros(1, dtype=bool)
        self._info = {}
        try:
            self.reset(seed=seed)
        except BaseException:
            self.close()
            raise

    def _ensure_open(self):
        if self._env is None:
            raise RuntimeError("Environment is closed")

    def reset(self, seed=0):
        self._ensure_open()
        obs, self._info = self._env.reset(seed=seed)
        self.observations[0] = obs
        self.rewards.fill(0)
        self.terminated.fill(False)
        self.truncated.fill(False)
        return self.observations, self._info

    def reset_done(self, mask, seed=0):
        self._ensure_open()
        mask = np.asarray(mask)
        if mask.shape != (1,):
            raise ValueError("SM64 reset mask must have shape (1,)")
        return self.reset(seed=seed) if bool(mask[0]) else (self.observations, self._info)

    def step(self, actions):
        self._ensure_open()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (1, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"SM64 actions must have shape (1, {self.action_dim}) and contain finite numbers")
        obs, reward, terminated, truncated, self._info = self._env.step(actions[0])
        self.observations[0] = obs
        self.rewards[0] = reward
        self.terminated[0] = terminated
        self.truncated[0] = truncated
        return self.observations, self.rewards, self.terminated, self.truncated, self._info

    def state(self, index=0):
        self._ensure_open()
        if index != 0:
            raise IndexError(index)
        state = dict(self._info.get("state") or self._env.native.state())
        state.update(
            success=bool(self._env.success), terminated=bool(self.terminated[0]),
            truncated=bool(self.truncated[0]), coins=int(self._env.coins),
            red_coins=int(self._env.red_coins), stars=int(self._env.stars),
            collected=sorted(self._env.collected),
        )
        return state

    def close(self):
        env = getattr(self, "_env", None)
        if env is not None:
            self._env = None
            env.close()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


def make_env(level, variant="", num_envs=1, seed=0, *, backend="rust", rom=DEFAULT_ROM):
    if backend == "rust":
        return BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed)
    if backend == "sm64":
        return ReferenceBatchEnv(level, variant=variant, num_envs=num_envs, seed=seed, rom=rom)
    raise ValueError(f"Unknown simulator backend: {backend}")
