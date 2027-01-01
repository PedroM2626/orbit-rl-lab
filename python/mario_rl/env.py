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
import warnings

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
        "mario_rl.dll"
        if sys.platform == "win32"
        else "libmario_rl.dylib" if sys.platform == "darwin" else "libmario_rl.so"
    )
    roots = [Path.cwd(), *Path(__file__).resolve().parents]
    for root in roots:
        directory = root / "target" / "release"
        candidates = [
            directory / filename,
            *directory.glob(f"{Path(filename).stem}-native-*{Path(filename).suffix}"),
        ]
        candidates = [p for p in candidates if p.is_file()]
        if candidates:
            # A content-addressed publication permits new processes to use a
            # build while an older DLL remains loaded by a running trainer.
            # A subsequent ordinary cargo build becomes the newest candidate.
            # Resolved, matching the explicit/env-var branch above: on Windows, `Path.cwd()` can report an
            # 8.3 short alias (e.g. after chdir into a temp directory on some CI runners), which would
            # otherwise compare unequal to another, already-resolved Path for the exact same file.
            return max(candidates, key=lambda p: p.stat().st_mtime_ns).resolve()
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
    if hasattr(lib, "mrl_create_character"):
        lib.mrl_create_character.argtypes = lib.mrl_create.argtypes + [ct.c_uint32]
        lib.mrl_create_character.restype = ct.c_void_p
    if hasattr(lib, "mrl_create_loadout"):
        lib.mrl_create_loadout.argtypes = lib.mrl_create.argtypes + [
            ct.c_uint32,
            ct.c_uint32,
        ]
        lib.mrl_create_loadout.restype = ct.c_void_p
    if hasattr(lib, "mrl_avatar_features"):
        lib.mrl_avatar_dim.argtypes = []
        lib.mrl_avatar_dim.restype = ct.c_size_t
        lib.mrl_avatar_features.argtypes = [ct.c_void_p, f32]
        lib.mrl_avatar_features.restype = ct.c_int
    lib.mrl_reset.argtypes = [ct.c_void_p, ct.c_uint64, f32]
    lib.mrl_reset.restype = ct.c_int
    lib.mrl_reset_done.argtypes = [ct.c_void_p, u8, ct.c_uint64, f32]
    lib.mrl_reset_done.restype = ct.c_int
    lib.mrl_step.argtypes = [ct.c_void_p, f32, f32, f32, u8, u8]
    lib.mrl_step.restype = ct.c_int
    if hasattr(lib, "mrl_step_extended"):
        lib.mrl_step_extended.argtypes = lib.mrl_step.argtypes
        lib.mrl_step_extended.restype = ct.c_int
    if hasattr(lib, "mrl_state_features"):
        lib.mrl_features_dim.argtypes = []
        lib.mrl_features_dim.restype = ct.c_size_t
        lib.mrl_state_features.argtypes = [ct.c_void_p, f32]
        lib.mrl_state_features.restype = ct.c_int
    if hasattr(lib, "mrl_step_repeat"):
        lib.mrl_step_repeat.argtypes = [
            ct.c_void_p,
            f32,
            f32,
            ct.c_size_t,
            ct.c_uint32,
            ct.c_uint8,
            f32,
            f32,
            u8,
            u8,
        ]
        lib.mrl_step_repeat.restype = ct.c_int
        lib.mrl_body_raycast.argtypes = [ct.c_void_p, f32, ct.c_size_t, ct.c_float, f32]
        lib.mrl_body_raycast.restype = ct.c_int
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
    if hasattr(lib, "mrl_physics_parameters_json"):
        lib.mrl_physics_parameters_json.argtypes = lib.mrl_state_json.argtypes
        lib.mrl_physics_parameters_json.restype = ct.c_size_t
    if hasattr(lib, "mrl_snapshot"):
        lib.mrl_snapshot.argtypes = [ct.c_void_p, ct.c_size_t]
        lib.mrl_snapshot.restype = ct.c_void_p
        lib.mrl_snapshot_destroy.argtypes = [ct.c_void_p]
        lib.mrl_snapshot_destroy.restype = None
        lib.mrl_restore.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, f32]
        lib.mrl_restore.restype = ct.c_int
    if hasattr(lib, "mrl_restore_many"):
        lib.mrl_restore_many.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_void_p), ct.c_size_t, f32]
        lib.mrl_restore_many.restype = ct.c_int
    if hasattr(lib, "mrl_follow"):
        lib.mrl_follow.argtypes = [ct.c_void_p, ct.c_size_t, f32, ct.c_int, f32]
        lib.mrl_follow.restype = ct.c_int
    if hasattr(lib, "mrl_set_health"):
        lib.mrl_set_health.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint32, f32]
        lib.mrl_set_health.restype = ct.c_int
    if hasattr(lib, "mrl_follow_ds"):
        i32 = ct.POINTER(ct.c_int32)
        lib.mrl_follow_ds.argtypes = [ct.c_void_p, ct.c_size_t, i32, f32]
        lib.mrl_follow_ds.restype = ct.c_int
        lib.mrl_set_ds_thwomp.argtypes = [ct.c_void_p, ct.c_size_t, i32]
        lib.mrl_set_ds_thwomp.restype = ct.c_int
    if hasattr(lib, "mrl_set_ds_thrower"):
        lib.mrl_set_ds_thrower.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int32)]
        lib.mrl_set_ds_thrower.restype = ct.c_int
    if hasattr(lib, "mrl_set_fire_bar"):
        lib.mrl_set_fire_bar.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.POINTER(ct.c_float)]
        lib.mrl_set_fire_bar.restype = ct.c_int
    if hasattr(lib, "mrl_set_flame_jet"):
        lib.mrl_set_flame_jet.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_float]
        lib.mrl_set_flame_jet.restype = ct.c_int
    if hasattr(lib, "mrl_set_galaxy_actor"):
        lib.mrl_set_galaxy_actor.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.POINTER(ct.c_float), ct.c_uint8]
        lib.mrl_set_galaxy_actor.restype = ct.c_int
    if hasattr(lib, "mrl_set_mesh_clock"):
        lib.mrl_set_mesh_clock.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_float]
        lib.mrl_set_mesh_clock.restype = ct.c_int
    if hasattr(lib, "mrl_render"):
        lib.mrl_render.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            u8,
        ]
        lib.mrl_render.restype = ct.c_int
    if hasattr(lib, "mrl_render_from"):
        lib.mrl_render_from.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
            u8,
        ]
        lib.mrl_render_from.restype = ct.c_int
    if hasattr(lib, "mrl_scene"):
        u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
        lib.mrl_scene.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            ct.c_size_t,
            u32,
            ct.c_void_p,
            ct.c_void_p,
        ]
        lib.mrl_scene.restype = ct.c_int
    if hasattr(lib, "mrl_raycast"):
        lib.mrl_raycast.argtypes = [ct.c_void_p, f32, ct.c_size_t, ct.c_float, f32]
        lib.mrl_raycast.restype = ct.c_int
    if hasattr(lib, "mrl_collide_groups"):
        lib.mrl_collide_groups.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            f32,
            ct.POINTER(ct.c_size_t),
        ]
        lib.mrl_collide_groups.restype = ct.c_int
    if hasattr(lib, "mrl_set_characters"):
        lib.mrl_set_characters.argtypes = [ct.c_void_p, u32, f32]
        lib.mrl_set_characters.restype = ct.c_int
    return lib


class Snapshot:
    """Immutable exact native state. Owns its memory independently of the source batch.

    Process-local, reusable, and transferable to batches of the identical level
    and variant. Close it when no longer needed (or use a context manager).
    """

    def __init__(self, env, index):
        self._lib = env._lib
        self.library_path = env.library_path
        self._handle = self._lib.mrl_snapshot(env._handle, index)
        if not self._handle:
            raise NativeError(env._error())
        self.terminated = bool(env.terminated[index])
        self.truncated = bool(env.truncated[index])

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.mrl_snapshot_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        if not self._handle:
            raise RuntimeError("Snapshot is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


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
        character: str | None = None,
        secondary_nozzle: str | None = None,
    ):
        if int(num_envs) != num_envs or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        level_path = Path(level).expanduser().resolve()
        if not level_path.is_file():
            raise FileNotFoundError(level_path)
        self.library_path = _find_library(library)
        self._lib = _bind(self.library_path)
        if library is None and not os.environ.get("MARIO_RL_LIBRARY") and not hasattr(self._lib, "mrl_step_repeat"):
            warnings.warn(f"Outdated native library {self.library_path} lacks mrl_step_repeat. "
                          "Rebuild with cargo build --release or set MARIO_RL_LIBRARY.", RuntimeWarning)
        self.num_envs = int(num_envs)
        self.obs_dim = int(self._lib.mrl_obs_dim())
        self.action_dim = int(self._lib.mrl_action_dim())
        self.level = level_path
        self.variant = variant
        create = self._lib.mrl_create
        character_id = []
        if character is not None:
            characters = {"mario": 0, "luigi": 1, "wario": 2, "yoshi": 3}
            if character not in characters:
                raise ValueError("character must be mario, luigi, wario or yoshi")
            if not hasattr(self._lib, "mrl_create_character"):
                raise NativeError("Rebuild the native library for character selection")
            create = self._lib.mrl_create_character
            character_id = [characters[character]]
        self.character = character
        if secondary_nozzle is not None:
            nozzles = {"hover": 0, "rocket": 1, "turbo": 2}
            if secondary_nozzle not in nozzles:
                raise ValueError("secondary_nozzle must be hover, rocket or turbo")
            if not hasattr(self._lib, "mrl_create_loadout"):
                raise NativeError(
                    "Rebuild the native library for secondary nozzle selection"
                )
            create = self._lib.mrl_create_loadout
            character_id = [
                character_id[0] if character_id else 2**32 - 1,
                nozzles[secondary_nozzle],
            ]
        self.secondary_nozzle = secondary_nozzle
        self._handle = create(
            str(level_path).encode("utf-8"),
            variant.encode("utf-8"),
            self.num_envs,
            _seed(seed),
            *character_id,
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
        return (
            value.decode("utf-8", errors="replace")
            if value
            else "Native simulation error"
        )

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
        self._check(
            self._lib.mrl_reset_done(self._handle, mask, _seed(seed), self.observations)
        )
        self._terminated[mask != 0] = 0
        self._truncated[mask != 0] = 0
        return self.observations, {}

    def set_characters(self, characters):
        """Assign per-slot characters (`0..3` or `mario`/`luigi`/`wario`/`yoshi`) across the batch."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_characters"):
            raise NativeError(
                "This native library does not support set_characters; rebuild it"
            )
        if len(characters) != self.num_envs:
            raise ValueError(f"characters must have length {self.num_envs}")
        ids = np.empty(self.num_envs, dtype=np.uint32)
        char_map = {"mario": 0, "luigi": 1, "wario": 2, "yoshi": 3}
        for i, ch in enumerate(characters):
            if isinstance(ch, str):
                key = ch.lower()
                if key not in char_map:
                    raise ValueError(f"unknown character: {ch}")
                ids[i] = char_map[key]
            else:
                iv = int(ch)
                if iv < 0 or iv > 3:
                    raise ValueError(f"character ID out of range: {iv}")
                ids[i] = iv
        self._check(self._lib.mrl_set_characters(self._handle, ids, self.observations))
        return self.observations

    def step(self, actions):
        self._ensure_open()
        actions = np.ascontiguousarray(actions, dtype=np.float32)
        extended = actions.shape == (self.num_envs, 8)
        if actions.shape != (self.num_envs, self.action_dim) and not extended:
            raise ValueError(
                f"actions must have shape ({self.num_envs}, {self.action_dim}) or ({self.num_envs}, 8)"
            )
        if extended and not hasattr(self._lib, "mrl_step_extended"):
            raise NativeError(
                "This native library does not support extended controls; build the updated library"
            )
        if not np.isfinite(actions).all():
            raise ValueError("actions must contain only finite numbers")
        # A one-row observation slice can already be contiguous. The Rust ABI
        # requires disjoint input/output buffers even in that case.
        if np.shares_memory(actions, self.observations):
            actions = actions.copy()
        self._check(
            (self._lib.mrl_step_extended if extended else self._lib.mrl_step)(
                self._handle,
                actions,
                self.observations,
                self.rewards,
                self._terminated,
                self._truncated,
            )
        )
        return self.observations, self.rewards, self.terminated, self.truncated, {}

    def avatar_features(self, out=None):
        """32 optional character/form/timer features, without serializing state JSON.

        Slots 0:4 character one-hot, 4:24 form one-hot (last slot reserved),
        24 remaining seconds/60, 25 energy, 26 wings, 27 metal, 28 phasing,
        29 flutter, 30 active ability/4, 31 Yoshi mouthful.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_avatar_features"):
            raise NativeError("Rebuild the native library for avatar features")
        shape = (self.num_envs, 32)
        if out is None:
            out = np.empty(shape, dtype=np.float32)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or not out.flags.aligned
        ):
            raise ValueError(
                f"avatar output must be writable aligned contiguous float32 {shape}"
            )
        if np.shares_memory(out, self.observations) or np.shares_memory(
            out, self.rewards
        ):
            raise ValueError("avatar output must not alias native step buffers")
        self._check(self._lib.mrl_avatar_features(self._handle, out))
        return out

    def state_features(self, out=None):
        """Batch mechanics features without JSON: water, nozzle, hover, dive, wall slide,
        Yoshi/flutter, Cloud Mario/charges/platforms and bound launch/beam flight.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_state_features"):
            raise NativeError(
                "This native library does not support mechanics features; rebuild it"
            )
        shape = (self.num_envs, int(self._lib.mrl_features_dim()))
        if out is None:
            out = np.empty(shape, dtype=np.float32)
        if out.shape != shape or out.dtype != np.float32 or not out.flags.c_contiguous:
            raise ValueError(
                f"feature output must be contiguous float32 with shape {shape}"
            )
        if np.shares_memory(out, self.observations):
            raise ValueError("feature output must not alias the observation buffer")
        self._check(self._lib.mrl_state_features(self._handle, out))
        return out

    def render(
        self,
        width: int = 64,
        height: int = 64,
        channels: int = 1,
        *,
        fov: float = 75.0,
        distance: float = 5.0,
        lift: float = 2.2,
        far: float = 60.0,
        out=None,
    ):
        """Chase-camera images of every environment, rendered natively in parallel: uint8 `(n, height, width, channels)`.

        No JSON and no Python per frame: the static geometry is prepared once inside the library and each frame is
        drawn straight from the simulator state. `channels` is 1 (grayscale) or 3 (RGB). Pass `out` to reuse a buffer.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_render"):
            raise NativeError("Rebuild the native library: mrl_render is missing")
        shape = (self.num_envs, int(height), int(width), int(channels))
        if (
            out is None
            or out.shape != shape
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            out = np.empty(shape, dtype=np.uint8)
        self._check(
            self._lib.mrl_render(
                self._handle,
                shape[2],
                shape[1],
                shape[3],
                fov,
                distance,
                lift,
                far,
                out,
            )
        )
        return out

    def render_from(self, eye, target, up, *, width=640, height=360, fov=45.0, far=200.0, index=0):
        """One environment seen from a camera you place: uint8 `(height, width, 3)`.

        Light beams are drawn at their real width and see-through. `mario_rl.galaxy_camera` gives the poses of
        Super Mario Galaxy's camera.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_render_from"):
            raise NativeError("Rebuild the native library: mrl_render_from is missing")
        pose = np.concatenate([np.asarray(v, dtype=np.float32).reshape(3) for v in (eye, target, up)])
        out = np.empty((int(height), int(width), 3), dtype=np.uint8)
        self._check(self._lib.mrl_render_from(self._handle, int(index), out.shape[1], out.shape[0], fov, far, pose, out))
        return out

    def raycast(self, rays, max_distance=20.0, out=None):
        """Read-only world-space rays `(N,K,6)` -> distances `(N,K)` in metres.

        Each ray is origin xyz + nonzero direction xyz. A miss returns the range;
        active geometric surfaces are measured on both sides. Player-specific
        pass-through rules, non-solid water, enemies/items/hazards are excluded.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_raycast"):
            raise NativeError("Rebuild the native library: mrl_raycast is missing")
        rays = np.asarray(rays, dtype=np.float32)
        if (
            rays.ndim != 3
            or rays.shape[0] != self.num_envs
            or rays.shape[2] != 6
            or not 1 <= rays.shape[1] <= 1024
            or self.num_envs * rays.shape[1] > 4_194_304
        ):
            raise ValueError("Expected bounded ray shape (num_envs,1..1024,6)")
        max_distance = float(max_distance)
        if not np.isfinite(max_distance) or not 0 < max_distance <= 10000:
            raise ValueError("Use finite max_distance in (0,10000]")
        original_rays = rays
        rays = np.ascontiguousarray(rays)
        if not rays.flags.aligned:
            rays = rays.copy()
        shape = rays.shape[:2]
        if out is None:
            out = np.empty(shape, dtype=np.float32)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or not out.flags.aligned
        ):
            raise ValueError(
                f"Ray output must be writable aligned contiguous float32 {shape}"
            )
        for protected in (
            original_rays,
            rays,
            self.observations,
            self.rewards,
            self._terminated,
            self._truncated,
        ):
            if np.shares_memory(out, protected):
                raise ValueError(
                    "Ray output must not alias inputs or native step buffers"
                )
        self._check(
            self._lib.mrl_raycast(self._handle, rays, shape[1], max_distance, out)
        )
        return out

    def sense(self, directions=None, max_distance=20.0, out=None):
        """Body-frame rays: local right/up/facing directions at the avatar center.

        Default: eight horizontal headings, down, forward/down and left/right/down.
        No state JSON, physics advance, RNG consumption or policy inference.
        """
        from .sensors import body_rays

        return self.raycast(body_rays(self.observations, directions), max_distance, out)

    @property
    def has_fast_rollout(self) -> bool:
        """Whether the library offers `step_repeat` and `sense_body`."""
        return hasattr(self._lib, "mrl_step_repeat")

    def step_repeat(self, first, held, repeat, ground_crouch=False):
        """One decision of up to `repeat` controls in a single native call.

        `first` is applied on the first control and `held` on the others. An
        environment stops when its episode ends. Returns the observations, the
        summed rewards and the terminated and truncated flags. `ground_crouch`
        ignores crouch off the ground.
        """
        self._ensure_open()
        if not self.has_fast_rollout:
            raise NativeError(
                "This native library does not support step_repeat; build the updated library"
            )
        first = np.ascontiguousarray(first, dtype=np.float32)
        held = np.ascontiguousarray(held, dtype=np.float32)
        shapes = ((self.num_envs, self.action_dim), (self.num_envs, 8))
        if first.shape not in shapes or held.shape != first.shape:
            raise ValueError(
                f"actions must have shape ({self.num_envs}, {self.action_dim}) or ({self.num_envs}, 8)"
            )
        if not np.isfinite(first).all() or not np.isfinite(held).all():
            raise ValueError("actions must contain only finite numbers")
        if not 1 <= int(repeat) <= 1024:
            raise ValueError("repeat must be in 1..1024")
        if np.shares_memory(first, self.observations):
            first = first.copy()
        if np.shares_memory(held, self.observations):
            held = held.copy()
        self._check(
            self._lib.mrl_step_repeat(
                self._handle,
                first,
                held,
                first.shape[1],
                int(repeat),
                bool(ground_crouch),
                self.observations,
                self.rewards,
                self._terminated,
                self._truncated,
            )
        )
        return self.observations, self.rewards, self.terminated, self.truncated, {}

    def sense_body(self, directions=None, max_distance=20.0, out=None):
        """`sense` with the rays built natively from each environment's state."""
        from .sensors import DEFAULT_DIRECTIONS

        self._ensure_open()
        if not self.has_fast_rollout:
            raise NativeError(
                "This native library does not support sense_body; build the updated library"
            )
        directions = np.ascontiguousarray(
            DEFAULT_DIRECTIONS if directions is None else directions, dtype=np.float32
        )
        if (
            directions.ndim != 2
            or directions.shape[1] != 3
            or not 1 <= len(directions) <= 1024
        ):
            raise ValueError("Use finite local directions of shape (1..1024,3)")
        max_distance = float(max_distance)
        if not np.isfinite(max_distance) or not 0 < max_distance <= 10000:
            raise ValueError("Use finite max_distance in (0,10000]")
        shape = (self.num_envs, len(directions))
        if out is None:
            out = np.empty(shape, dtype=np.float32)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or not out.flags.aligned
        ):
            raise ValueError(
                f"Ray output must be writable aligned contiguous float32 {shape}"
            )
        for protected in (
            directions,
            self.observations,
            self.rewards,
            self._terminated,
            self._truncated,
        ):
            if np.shares_memory(out, protected):
                raise ValueError(
                    "Ray output must not alias inputs or native step buffers"
                )
        self._check(
            self._lib.mrl_body_raycast(
                self._handle, directions, len(directions), max_distance, out
            )
        )
        return out

    def collide_groups(self, group_size: int, radius: float = 0.45, restitution: float = 0.35) -> int:
        """Resolve 3D pairwise elastic body-to-body collisions within `group_size` MARL arenas."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_collide_groups"):
            raise NativeError("Rebuild the native library for mrl_collide_groups")
        contacts = ct.c_size_t(0)
        self._check(
            self._lib.mrl_collide_groups(
                self._handle,
                int(group_size),
                float(radius),
                float(restitution),
                self.observations,
                ct.byref(contacts),
            )
        )
        return int(contacts.value)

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

    def physics_parameters(self, index=0):
        """Offline character/form parameters and body radius from native code.

        These are the table used by step; profile-specific integrators such as
        Sunshine can override individual rules. This is outside the fast path.
        """
        self._ensure_open()
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        if not hasattr(self._lib, "mrl_physics_parameters_json"):
            raise NativeError(
                "Rebuild the native library for physics parameter inspection"
            )
        function = self._lib.mrl_physics_parameters_json
        required = function(self._handle, index, None, 0)
        if required == 0:
            raise NativeError(self._error())
        data = ct.create_string_buffer(required)
        if function(self._handle, index, data, required) != required:
            raise NativeError(self._error())
        return json.loads(data.value.decode("utf-8"))

    def snapshot(self, index=0):
        """Capture every hidden timer, dynamic object, input latch and reward state."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_snapshot"):
            raise NativeError("Rebuild the native library to enable exact snapshots")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        return Snapshot(self, index)

    def restore_many(self, snapshots):
        """Put each `{environment: snapshot}` in place in one call."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_restore_many"):
            raise NativeError("Rebuild the native library for restore_many")
        for snapshot in snapshots.values():
            if not isinstance(snapshot, Snapshot) or not snapshot._handle:
                raise ValueError("Expected an open native Snapshot")
            if self.library_path != snapshot.library_path:
                raise ValueError("Snapshot and batch must use the same native library")
        count = len(snapshots)
        self._check(self._lib.mrl_restore_many(
            self._handle, (ct.c_size_t * count)(*snapshots),
            (ct.c_void_p * count)(*(s._handle for s in snapshots.values())), count, self.observations))
        for index, snapshot in snapshots.items():
            self._terminated[index], self._truncated[index] = snapshot.terminated, snapshot.truncated
            self.rewards[index] = 0
        return self.observations, {}

    def follow(self, position, velocity, grounded, up=(0.0, 1.0, 0.0), index=0):
        """Put the character where a running game has him; the mechanisms keep their clock."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_follow"):
            raise NativeError("Rebuild the native library to follow a running game")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        pose = np.concatenate([position, velocity, up]).astype(np.float32)
        if pose.shape != (9,):
            raise ValueError("position, velocity and up need three values each")
        self._check(self._lib.mrl_follow(self._handle, index, pose, int(bool(grounded)), self.observations[index]))
        self._terminated[index] = self._truncated[index] = 0
        return self.observations

    def set_health(self, health, index=0):
        """Lower the health of the character to `health`; one who has less keeps it."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_health"):
            raise NativeError("Rebuild the native library to set the health")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        if int(health) < 1:
            raise ValueError("health must be positive")
        self._check(self._lib.mrl_set_health(self._handle, index, int(health), self.observations[index]))
        return self.observations

    def follow_ds(self, player, index=0):
        """Put the player of a ``ds_body`` level exactly where a running Super Mario 64 DS has him.

        `player` holds the game's own 33 integers; `tools/compare_sm64ds_course.py` lists them.
        """
        self._ensure_open()
        if not hasattr(self._lib, "mrl_follow_ds"):
            raise NativeError("Rebuild the native library to follow a running Super Mario 64 DS")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        if len(player) != 33:
            raise ValueError("player needs 33 integers")
        values = (ct.c_int32 * 33)(*(int(value) for value in player))
        self._check(self._lib.mrl_follow_ds(self._handle, index, values, self.observations[index]))
        self._terminated[index] = self._truncated[index] = 0
        return self.observations

    def set_ds_thwomp(self, height, speed, state, timer, hold, index=0):
        """Put the Super Mario 64 DS Thwomp where a running game's stands: height over its home and speed in fx32."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_ds_thwomp"):
            raise NativeError("Rebuild the native library to follow a running Super Mario 64 DS")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        values = (ct.c_int32 * 5)(int(height), int(speed), int(state), int(timer), int(hold))
        self._check(self._lib.mrl_set_ds_thwomp(self._handle, index, values))

    def set_ds_thrower(self, x, y, z, yaw, target, turn_rate, phase, timer, index=0):
        """Put the Super Mario 64 DS Heave-Ho where a running game's stands: position in fx32 game units, yaw,
        target yaw, turn rate, phase (0 wander, 1 chase, 2 grab, 3 pause) and timer."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_ds_thrower"):
            raise NativeError("Rebuild the native library to follow a running Heave-Ho")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        values = (ct.c_int32 * 8)(*(int(v) for v in (x, y, z, yaw, target, turn_rate, phase, timer)))
        self._check(self._lib.mrl_set_ds_thrower(self._handle, index, values))

    def set_fire_bar(self, hazard, direction, index=0):
        """Turn the fire bar with id `hazard` to point along `direction`, before the `follow` or step that shows it."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_fire_bar"):
            raise NativeError("Rebuild the native library to turn a fire bar")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        self._check(self._lib.mrl_set_fire_bar(self._handle, index, hazard.encode(), (ct.c_float * 3)(*direction)))

    def set_flame_jet(self, hazard, seconds, index=0):
        """Put the flame jet with id `hazard` `seconds` after it began to burn; the rest of its cycle follows."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_flame_jet"):
            raise NativeError("Rebuild the native library to set a flame jet")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        self._check(self._lib.mrl_set_flame_jet(self._handle, index, hazard.encode(), seconds))

    def set_galaxy_actor(self, enemy, position, velocity, there=True, index=0):
        """Put the Galaxy enemy with id `enemy` where a running game has it, before the `follow` or step that shows it.
        `velocity` is in the game's units per frame."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_galaxy_actor"):
            raise NativeError("Rebuild the native library to place a Galaxy enemy")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        pose = (ct.c_float * 6)(*position, *velocity)
        self._check(self._lib.mrl_set_galaxy_actor(self._handle, index, enemy.encode(), pose, bool(there)))

    def set_mesh_clock(self, mesh, seconds, index=0):
        """Set the motion clock of the mesh with id `mesh`, before the `follow` or step that shows it."""
        self._ensure_open()
        if not hasattr(self._lib, "mrl_set_mesh_clock"):
            raise NativeError("Rebuild the native library to set the clock of a mechanism")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        self._check(self._lib.mrl_set_mesh_clock(self._handle, index, mesh.encode(), seconds))

    def restore(self, snapshot, mask=None):
        """Broadcast an exact state to all slots or a mask, without replaying actions."""
        self._ensure_open()
        if not isinstance(snapshot, Snapshot) or not snapshot._handle:
            raise ValueError("Expected an open native Snapshot")
        if self.library_path != snapshot.library_path:
            raise ValueError("Snapshot and batch must use the same native library")
        if mask is None:
            selected = np.ones(self.num_envs, dtype=bool)
            pointer = None
        else:
            values = np.asarray(mask)
            if values.shape != (self.num_envs,):
                raise ValueError("Invalid restore mask shape")
            selected = values != 0
            values = np.ascontiguousarray(selected, dtype=np.uint8)
            pointer = ct.c_void_p(values.ctypes.data)
        self._check(
            self._lib.mrl_restore(
                self._handle, snapshot._handle, pointer, self.observations
            )
        )
        self._terminated[selected] = snapshot.terminated
        self._truncated[selected] = snapshot.truncated
        self.rewards[selected] = 0
        return self.observations, {}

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
