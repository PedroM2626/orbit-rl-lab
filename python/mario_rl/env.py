"""ctypes bindings to the stable mrl_ C ABI.

Output arrays are reused by the next step/reset. Copy them before preserving a
trajectory. One BatchEnv must be accessed from one thread at a time. Independent
instances may be driven from separate threads (CDLL releases Python's GIL).
"""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np


class NativeError(RuntimeError):
    """The native simulator rejected an operation."""


def _find_library(explicit: str | Path | None) -> Path:
    selected = explicit or os.environ.get("MARIO_RL_LIBRARY")
    if selected:
        path = Path(selected).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Native library does not exist: {path}")
        return path
    filename = (
        "mario_rl.dll" if sys.platform == "win32"
        else "libmario_rl.dylib" if sys.platform == "darwin"
        else "libmario_rl.so"
    )
    roots = [Path.cwd(), *Path(__file__).resolve().parents]
    for root in roots:
        candidate = root / "target" / "release" / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Cannot find {filename}. Run `cargo build --release` in the repository, "
        "or set MARIO_RL_LIBRARY to its absolute path."
    )


def _seed(value: int) -> int:
    value = int(value)
    if not 0 <= value < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return value


def _bind(path: Path):
    lib = ct.CDLL(str(path))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.mrl_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t, ct.c_uint64]
    lib.mrl_create.restype = ct.c_void_p
    lib.mrl_reset.argtypes = [ct.c_void_p, ct.c_uint64, f32]
    lib.mrl_reset.restype = ct.c_int
    lib.mrl_reset_done.argtypes = [ct.c_void_p, u8, ct.c_uint64, f32]
    lib.mrl_reset_done.restype = ct.c_int
    lib.mrl_step.argtypes = [ct.c_void_p, f32, f32, f32, u8, u8]
    lib.mrl_step.restype = ct.c_int
    lib.mrl_destroy.argtypes = [ct.c_void_p]
    lib.mrl_destroy.restype = None
    lib.mrl_last_error.argtypes = []
    lib.mrl_last_error.restype = ct.c_char_p
    lib.mrl_obs_dim.argtypes = []
    lib.mrl_obs_dim.restype = ct.c_size_t
    lib.mrl_action_dim.argtypes = []
    lib.mrl_action_dim.restype = ct.c_size_t
    lib.mrl_state_json.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.mrl_state_json.restype = ct.c_size_t
    return lib


class BatchEnv:
    """One FFI call per batch; no automatic episode resets.

    Actions have shape ``(num_envs, 5)``: move_x, move_z, jump, crouch,
    spin. Components are clamped to [-1, 1] by the simulator. Buttons are
    active above 0.5. Observations are compact float32 state features.
    """

    def __init__(
        self,
        level: str | Path,
        variant: str = "",
        num_envs: int = 1,
        seed: int = 0,
        *,
        library: str | Path | None = None,
    ):
        if int(num_envs) != num_envs or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        level_path = Path(level).expanduser().resolve()
        if not level_path.is_file():
            raise FileNotFoundError(level_path)
        self.library_path = _find_library(library)
        self._lib = _bind(self.library_path)
        self.num_envs = int(num_envs)
        self.obs_dim = int(self._lib.mrl_obs_dim())
        self.action_dim = int(self._lib.mrl_action_dim())
        self.level = level_path
        self.variant = variant
        self._handle = self._lib.mrl_create(
            str(level_path).encode("utf-8"), variant.encode("utf-8"),
            self.num_envs, _seed(seed),
        )
        if not self._handle:
            raise NativeError(self._error())
        self.observations = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
        self.rewards = np.empty(self.num_envs, dtype=np.float32)
        self._terminated = np.zeros(self.num_envs, dtype=np.uint8)
        self._truncated = np.zeros(self.num_envs, dtype=np.uint8)
        self.terminated = self._terminated.view(np.bool_)
        self.truncated = self._truncated.view(np.bool_)
        self.reset(seed=seed)

    def _error(self) -> str:
        value = self._lib.mrl_last_error()
        return value.decode("utf-8", errors="replace") if value else "Native simulation error"

    def _check(self, result: int):
        if result != 0:
            raise NativeError(self._error())

    def _ensure_open(self):
        if not self._handle:
            raise RuntimeError("Environment is closed")

    def reset(self, seed: int = 0):
        self._ensure_open()
        self._check(self._lib.mrl_reset(self._handle, _seed(seed), self.observations))
        self._terminated.fill(0)
        self._truncated.fill(0)
        return self.observations, {}

    def reset_done(self, mask, seed: int = 0):
        """Reset only masked episodes, returning current observations for all."""
        self._ensure_open()
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.shape != (self.num_envs,):
            raise ValueError(f"mask must have shape ({self.num_envs},)")
        mask = (mask != 0).astype(np.uint8)
        self._check(self._lib.mrl_reset_done(self._handle, mask, _seed(seed), self.observations))
        self._terminated[mask != 0] = 0
        self._truncated[mask != 0] = 0
        return self.observations, {}

    def step(self, actions):
        self._ensure_open()
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"actions must have shape ({self.num_envs}, {self.action_dim})")
        if not np.isfinite(actions).all():
            raise ValueError("actions must contain only finite numbers")
        # A one-row observation slice can already be contiguous. The Rust ABI
        # requires disjoint input/output buffers even in that case.
        if np.shares_memory(actions, self.observations):
            actions = actions.copy()
        self._check(self._lib.mrl_step(
            self._handle, actions, self.observations, self.rewards,
            self._terminated, self._truncated,
        ))
        return self.observations, self.rewards, self.terminated, self.truncated, {}

    def state(self, index: int = 0) -> dict:
        """Debug snapshot; not part of the fast training path."""
        self._ensure_open()
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        required = self._lib.mrl_state_json(self._handle, index, None, 0)
        if required == 0:
            raise NativeError(self._error())
        data = ct.create_string_buffer(required)
        written = self._lib.mrl_state_json(self._handle, index, data, required)
        if written != required:
            raise NativeError(self._error())
        return json.loads(data.value.decode("utf-8"))

    def close(self):
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.mrl_destroy(handle)
            self._handle = None

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()
