"""Batch stepped on an NVIDIA GPU, with observations as PyTorch CUDA tensors.

Needs the library built by `tools/build.ps1 -Gpu` (``target/gpu``). The kernels are the
simulator sources compiled for the GPU, so levels and mechanics are the CPU ones; the
GPU math library rounds some functions differently, so trajectories can drift from CPU
ones. Check anything found on the GPU (routes, successes) with `download`.
"""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import torch

from .env import BatchEnv, NativeError

ROOT = Path(__file__).resolve().parents[2]
OBS_DIM = 64
_PolicyReplay = ct.CFUNCTYPE(ct.c_int, ct.c_uint32)
ACTION_DIM = 5
FEATURE_DIM, AVATAR_DIM = 12, 32
# The IDs of `mrl_create_loadout`; `_UNSET` keeps the level's own choice.
_CHARACTERS = {None: 2**32 - 1, "mario": 0, "luigi": 1, "wario": 2, "yoshi": 3}
_NOZZLES = {None: 2**32 - 1, "hover": 0, "rocket": 1, "turbo": 2}


def default_library() -> Path:
    if override := os.environ.get("MARIO_RL_GPU_LIBRARY"):
        return Path(override)
    name = "mario_rl.dll" if os.name == "nt" else "libmario_rl.so"
    directory = ROOT / "target" / "gpu" / "release"
    regular = directory / name
    published = directory.glob(f"{regular.stem}-native-*{regular.suffix}")
    return max(
        (p for p in [regular, *published] if p.is_file()),
        key=lambda p: p.stat().st_mtime_ns,
        default=regular,
    )


def _bind(path: Path):
    lib = ct.CDLL(str(path))
    if not hasattr(lib, "mrl_gpu_create"):
        raise NativeError(f"{path} has no GPU batch; build it with tools/build.ps1 -Gpu")
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    u64 = np.ctypeslib.ndpointer(np.uint64, flags="C_CONTIGUOUS")
    h, address = ct.c_void_p, ct.c_uint64
    signatures = {
        "mrl_gpu_create": (
            [ct.c_char_p, ct.c_char_p, ct.c_size_t, ct.c_uint64] + [ct.c_uint32] * 2,
            h,
        ),
        "mrl_gpu_render": ([h] + [ct.c_size_t] * 3 + [ct.c_float] * 4 + [address], ct.c_int),
        "mrl_gpu_features": ([h, ct.c_uint8, address], ct.c_int),
        "mrl_gpu_destroy": ([h], None),
        "mrl_gpu_sizes": ([h, u64], ct.c_int),
        "mrl_gpu_reset": ([h, address, ct.c_uint64, address], ct.c_int),
        "mrl_gpu_step_repeat": (
            [h, address, address, ct.c_size_t, ct.c_uint32, ct.c_uint8] + [address] * 4,
            ct.c_int,
        ),
        "mrl_gpu_body_raycast": ([h, f32, ct.c_size_t, ct.c_float, address], ct.c_int),
        "mrl_gpu_prefetch": ([h, ct.POINTER(ct.c_size_t), ct.c_size_t], ct.c_int),
        "mrl_gpu_download": ([h, ct.c_size_t, h, ct.c_size_t], ct.c_int),
        "mrl_gpu_upload": ([h, ct.c_size_t, h, ct.c_size_t], ct.c_int),
        "mrl_gpu_snapshot": ([h, ct.c_size_t], h),
        "mrl_gpu_snapshot_destroy": ([h], None),
        "mrl_gpu_restore": (
            [h, ct.POINTER(ct.c_size_t), ct.POINTER(h), ct.c_size_t, address],
            ct.c_int,
        ),
        "mrl_gpu_used": ([h, ct.c_size_t, u64], ct.c_int),
        "mrl_last_error": ([], ct.c_char_p),
    }
    if hasattr(lib, "mrl_gpu_step_autoreset"):
        signatures["mrl_gpu_step_autoreset"] = (
            signatures["mrl_gpu_step_repeat"][0] + [address, address, ct.c_uint64], ct.c_int
        )
    if hasattr(lib, "mrl_gpu_rollout"):
        signatures["mrl_gpu_rollout"] = (
            [h, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint64, ct.c_uint32, ct.c_float,
             ct.POINTER(ct.c_uint64), _PolicyReplay], ct.c_int
        )
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, result
    if hasattr(lib, "mrl_gpu_collide_groups"):
        lib.mrl_gpu_collide_groups.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_float,
            ct.c_float,
            ct.c_uint64,
        ]
        lib.mrl_gpu_collide_groups.restype = ct.c_int
    if hasattr(lib, "mrl_gpu_set_characters"):
        lib.mrl_gpu_set_characters.argtypes = [
            ct.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS"),
            ct.c_uint64,
        ]
        lib.mrl_gpu_set_characters.restype = ct.c_int
    return lib


class GpuSnapshot:
    """One environment's state, kept on the device."""

    def __init__(self, lib, handle):
        self._lib, self._handle = lib, handle
        self._waiting = set()  # `HostGpuBatchEnv`s that still have to restore it

    def close(self):
        for env in tuple(self._waiting):
            env._flush()
        if self._handle:
            self._lib.mrl_gpu_snapshot_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class GpuBatchEnv:
    """The GPU counterpart of `BatchEnv.step_repeat`, `reset_done`, `sense_body` and `render`.

    `observations`, `rewards`, `terminated` and `truncated` are tensors on `device`
    that every call writes in place.
    """

    def __init__(
        self,
        level,
        num_envs,
        variant="",
        seed=0,
        library=None,
        *,
        character=None,
        secondary_nozzle=None,
    ):
        if character not in _CHARACTERS:
            raise ValueError("character must be mario, luigi, wario or yoshi")
        if secondary_nozzle not in _NOZZLES:
            raise ValueError("secondary_nozzle must be hover, rocket or turbo")
        if not torch.cuda.is_available():
            raise NativeError("PyTorch sees no CUDA device")
        path = Path(library or default_library()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{path}: build it with tools/build.ps1 -Gpu")
        self._lib = _bind(path)
        self.library, self.level, self.variant = path, str(Path(level).resolve()), variant
        self.num_envs = int(num_envs)
        self.character, self.secondary_nozzle = character, secondary_nozzle
        self.device = torch.device("cuda", 0)
        # PyTorch creates the device's primary context, which the library then shares.
        torch.zeros(1, device=self.device)
        self.observations = torch.empty((self.num_envs, OBS_DIM), dtype=torch.float32, device=self.device)
        self.rewards = torch.empty(self.num_envs, dtype=torch.float32, device=self.device)
        self._terminated = torch.empty(self.num_envs, dtype=torch.uint8, device=self.device)
        self._truncated = torch.empty(self.num_envs, dtype=torch.uint8, device=self.device)
        self._mask = torch.empty(self.num_envs, dtype=torch.uint8, device=self.device)
        self._handle = self._lib.mrl_gpu_create(
            self.level.encode(),
            variant.encode(),
            self.num_envs,
            seed,
            _CHARACTERS[character],
            _NOZZLES[secondary_nozzle],
        )
        if not self._handle:
            raise NativeError(self._error())
        self._mirror = None
        self.reset(seed)

    def _error(self):
        return self._lib.mrl_last_error().decode(errors="replace")

    def _check(self, status):
        if status:
            raise NativeError(self._error())

    def _open(self):
        if not self._handle:
            raise RuntimeError("environment is closed")

    @property
    def device_bytes(self):
        """(compiled level, one environment's block) in bytes."""
        sizes = np.zeros(2, np.uint64)
        self._check(self._lib.mrl_gpu_sizes(self._handle, sizes))
        return int(sizes[0]), int(sizes[1])

    def _mask_address(self, mask):
        if mask is None:
            return 0
        mask = torch.as_tensor(mask, device=self.device)
        if mask.shape != (self.num_envs,):
            raise ValueError("Invalid reset mask shape")
        self._mask.copy_(mask != 0)
        return self._mask.data_ptr()

    def reset(self, seed=0):
        self._open()
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_reset(self._handle, 0, seed, self.observations.data_ptr())
        )
        self._terminated.zero_()
        self._truncated.zero_()
        return self.observations

    def reset_done(self, mask, seed=0):
        self._open()
        if mask is None:
            return self.reset(seed)
        address = self._mask_address(mask)
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_reset(
                self._handle, address, seed, self.observations.data_ptr()
            )
        )
        selected = self._mask.bool()
        self._terminated.masked_fill_(selected, 0)
        self._truncated.masked_fill_(selected, 0)
        return self.observations

    def _wait_for_inputs(self):
        # Native calls use the driver's default stream and complete synchronously.
        # PyTorch side streams can still have pending writes to our input buffers.
        stream = torch.cuda.current_stream(self.device)
        if stream.cuda_stream:
            stream.synchronize()

    def _actions(self, actions):
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        if actions.ndim != 2 or len(actions) != self.num_envs or actions.shape[1] not in (5, 8):
            raise ValueError(f"actions must have shape ({self.num_envs}, 5) or (.., 8)")
        return actions.contiguous()

    def step_repeat(self, first, held, repeat, ground_crouch=False):
        """As `BatchEnv.step_repeat`, on tensors. Returns (observations, rewards,
        terminated, truncated), which are this object's own tensors."""
        return self._step(first, held, repeat, ground_crouch, None)

    def step_autoreset(self, first, held, repeat, seed, ground_crouch=False):
        """Step, then reset finished slots using seed + slot in the same kernel.

        Returns next observations, rewards, terminated, truncated, native success
        and pre-reset observations. The two observation buffers and reward are
        reusable views. Copy any values needed beyond the next step.
        """
        return self._step(first, held, repeat, ground_crouch, int(seed))

    def _step(self, first, held, repeat, ground_crouch, reset_seed):
        self._open()
        if not 1 <= int(repeat) <= 1024:
            raise ValueError("repeat must be in 1..1024")
        first, held = self._actions(first), self._actions(held)
        if held.shape != first.shape:
            raise ValueError("first and held actions must have the same shape")
        step = self._lib.mrl_gpu_step_repeat
        extra = ()
        if reset_seed is not None:
            if not hasattr(self._lib, "mrl_gpu_step_autoreset"):
                raise NativeError("This GPU library lacks autoreset. Rebuild with tools/build.ps1 -Gpu")
            self._outcomes()
            step = self._lib.mrl_gpu_step_autoreset
            extra = (self._reached.data_ptr(), self._success.data_ptr(), reset_seed)
        self._wait_for_inputs()
        self._check(
            step(
                self._handle,
                first.data_ptr(),
                held.data_ptr(),
                first.shape[1],
                int(repeat),
                bool(ground_crouch),
                self.observations.data_ptr(),
                self.rewards.data_ptr(),
                self._terminated.data_ptr(),
                self._truncated.data_ptr(),
                *extra,
            )
        )
        result = self.observations, self.rewards, self.terminated, self.truncated
        if reset_seed is not None:
            return (*result, self._success.bool(), self._reached)
        return result

    def _outcomes(self):
        if not hasattr(self, "_reached"):
            self._reached = torch.empty_like(self.observations)
            self._success = torch.empty_like(self._terminated)
        return self._reached, self._success

    def _rollout(self, steps, first, held, repeat, seed, rays, distance, replay):
        """Drive pre-captured policy replays on the default stream.

        Call sense_body first. The last raycast becomes the next rollout's
        input. The callback must never re-enter the simulator or change streams.
        """
        self._open()
        if not hasattr(self._lib, "mrl_gpu_rollout"):
            raise NativeError("Rebuild the GPU library with tools/build.ps1 -Gpu for native rollouts")
        if torch.cuda.current_stream(self.device).cuda_stream:
            raise ValueError("native rollouts require the default CUDA stream")
        if not 1 <= steps <= 4096 or not 1 <= repeat <= 1024:
            raise ValueError("invalid steps or repeat")
        for x in (first, held, rays):
            if (x.ndim != 2 or x.shape[0] != self.num_envs or x.device != self.device
                    or x.dtype != torch.float32 or not x.is_contiguous()):
                raise ValueError("expected contiguous CUDA float32 action and ray buffers")
        if first.shape != held.shape or first.shape[1] not in (5, 8) or not 1 <= rays.shape[1] <= 1024:
            raise ValueError("invalid action or ray width")
        buffers = (first, held, self.observations, self.rewards, self._terminated, self._truncated,
                   *self._outcomes(), rays)
        pointers = (ct.c_uint64 * len(buffers))(*(x.data_ptr() for x in buffers))
        failure = []

        @_PolicyReplay
        def callback(i):
            try:
                replay(i)
                return 0
            except BaseException as error:
                failure.append(error)
                return -1

        code = self._lib.mrl_gpu_rollout(self._handle, steps, first.shape[1], repeat, seed,
                                         rays.shape[1], distance, pointers, callback)
        if failure:
            raise failure[0] from NativeError(self._error())
        self._check(code)

    @property
    def terminated(self):
        return self._terminated.bool()

    @property
    def truncated(self):
        return self._truncated.bool()

    def sense_body(self, directions=None, max_distance=20.0, out=None):
        from .sensors import DEFAULT_DIRECTIONS

        self._open()
        directions = np.ascontiguousarray(
            DEFAULT_DIRECTIONS if directions is None else directions, dtype=np.float32
        )
        if directions.ndim != 2 or directions.shape[1] != 3:
            raise ValueError("Use local directions of shape (rays, 3)")
        shape = (self.num_envs, len(directions))
        if out is None:
            out = torch.empty(shape, dtype=torch.float32, device=self.device)
        if (
            tuple(out.shape) != shape
            or out.dtype != torch.float32
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"Ray output must be a contiguous float32 {shape} on {self.device}")
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_body_raycast(
                self._handle, directions, len(directions), float(max_distance), out.data_ptr()
            )
        )
        return out

    def render(
        self,
        width=64,
        height=64,
        channels=1,
        *,
        fov=75.0,
        distance=5.0,
        lift=2.2,
        far=60.0,
        out=None,
    ):
        """`BatchEnv.render` on the device: a uint8 tensor `(n, height, width, channels)`."""
        self._open()
        shape = (self.num_envs, int(height), int(width), int(channels))
        if out is None:
            out = torch.empty(shape, dtype=torch.uint8, device=self.device)
        if (
            tuple(out.shape) != shape
            or out.dtype != torch.uint8
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"Image output must be a contiguous uint8 {shape} on {self.device}")
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_render(
                self._handle,
                shape[2],
                shape[1],
                shape[3],
                fov,
                distance,
                lift,
                far,
                out.data_ptr(),
            )
        )
        return out

    def _features(self, avatar, width, out):
        self._open()
        shape = (self.num_envs, width)
        if out is None:
            out = torch.empty(shape, dtype=torch.float32, device=self.device)
        if (
            tuple(out.shape) != shape
            or out.dtype != torch.float32
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"Feature output must be a contiguous float32 {shape} on {self.device}")
        self._wait_for_inputs()
        self._check(self._lib.mrl_gpu_features(self._handle, avatar, out.data_ptr()))
        return out

    def collide_groups(self, group_size: int, radius: float = 0.45, restitution: float = 0.35):
        """Resolve 3D pairwise elastic body-to-body collisions within `group_size` MARL arenas on GPU."""
        self._open()
        if not hasattr(self._lib, "mrl_gpu_collide_groups"):
            raise NativeError("Rebuild the GPU library with tools/build.ps1 -Gpu for mrl_gpu_collide_groups")
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_collide_groups(
                self._handle,
                int(group_size),
                float(radius),
                float(restitution),
                self.observations.data_ptr(),
            )
        )
        return self.observations

    def state_features(self, out=None):
        """`BatchEnv.state_features` as a tensor."""
        return self._features(False, FEATURE_DIM, out)

    def avatar_features(self, out=None):
        """`BatchEnv.avatar_features` as a tensor."""
        return self._features(True, AVATAR_DIM, out)

    def cpu_mirror(self):
        """A CPU `BatchEnv` of the same level, from the same library, for transfers."""
        if self._mirror is None:
            self._mirror = BatchEnv(
                self.level,
                variant=self.variant,
                num_envs=1,
                library=self.library,
                character=self.character,
                secondary_nozzle=self.secondary_nozzle,
            )
        return self._mirror

    def prefetch(self, indices):
        """Fetches those states in one launch for the `download`/`state` calls that
        follow, which until the next change of state cost no launch each."""
        self._open()
        ids = (ct.c_size_t * len(indices))(*(int(i) for i in indices))
        self._check(self._lib.mrl_gpu_prefetch(self._handle, ids, len(ids)))

    def download(self, index, env=None, slot=0):
        """Copies environment `index` into `slot` of `env` (default: `cpu_mirror()`)."""
        self._open()
        env = env or self.cpu_mirror()
        self._check_cpu_batch(env)
        self._check(self._lib.mrl_gpu_download(self._handle, index, env._handle, slot))
        return env

    def upload(self, index, env, slot=0):
        """Replaces environment `index` with `slot` of a CPU batch built by this library."""
        self._open()
        self._check_cpu_batch(env)
        self._check(self._lib.mrl_gpu_upload(self._handle, index, env._handle, slot))

    def _check_cpu_batch(self, env):
        # Rust handles are internal objects. A different build may use a
        # different layout, even when it exposes exactly the same C API.
        if not isinstance(env, BatchEnv) or not env._handle:
            raise ValueError("Expected an open CPU batch")
        if env._lib._handle != self._lib._handle:
            raise ValueError("CPU and GPU batches must use the same native library")

    def state(self, index=0):
        """Debug snapshot of one environment, through the CPU mirror."""
        return self.download(index).state(0)

    def snapshot(self, index=0):
        self._open()
        handle = self._lib.mrl_gpu_snapshot(self._handle, index)
        if not handle:
            raise NativeError(self._error())
        return GpuSnapshot(self._lib, handle)

    def used_bytes(self, index=0):
        """Device bytes environment `index` has in use (state and its collections)."""
        self._open()
        used = np.zeros(1, np.uint64)
        self._check(self._lib.mrl_gpu_used(self._handle, index, used))
        return int(used[0])

    def restore(self, snapshot, mask=None):
        """Puts `snapshot` into the masked environments (all when `mask` is None)."""
        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()
        if mask is not None and np.shape(mask) != (self.num_envs,):
            raise ValueError("Invalid restore mask shape")
        ids = np.arange(self.num_envs) if mask is None else np.flatnonzero(np.asarray(mask))
        return self.restore_many({int(i): snapshot for i in ids})

    def set_characters(self, characters):
        """Assign per-slot characters (`0..3` or `mario`/`luigi`/`wario`/`yoshi`) on GPU."""
        self._open()
        if not hasattr(self._lib, "mrl_gpu_set_characters"):
            raise NativeError("This native library does not support mrl_gpu_set_characters")
        if len(characters) != self.num_envs:
            raise ValueError(f"characters must have length {self.num_envs}")
        ids = np.empty(self.num_envs, dtype=np.uint32)
        for i, ch in enumerate(characters):
            if isinstance(ch, str):
                key = ch.lower()
                if key not in _CHARACTERS or _CHARACTERS[key] is None:
                    raise ValueError(f"unknown character: {ch}")
                ids[i] = _CHARACTERS[key]
            else:
                iv = int(ch)
                if iv < 0 or iv > 3:
                    raise ValueError(f"character ID out of range: {iv}")
                ids[i] = iv
        self._check(
            self._lib.mrl_gpu_set_characters(self._handle, ids, self.observations.data_ptr())
        )
        return self.observations

    def _check_snapshot(self, snapshot):
        # A CPU `Snapshot` also has a handle, to a different kind of object.
        if not isinstance(snapshot, GpuSnapshot) or not snapshot._handle:
            raise ValueError("Expected an open GPU snapshot (from this batch's `snapshot`)")
        if snapshot._lib._handle != self._lib._handle:
            raise ValueError("Snapshot and GPU batch must use the same native library")

    def restore_many(self, snapshots):
        """Puts each `{environment: snapshot}` in place with a single launch."""
        self._open()
        if not snapshots:
            return self.observations
        for snapshot in snapshots.values():
            self._check_snapshot(snapshot)
        count = len(snapshots)
        ids = (ct.c_size_t * count)(*snapshots)
        handles = (ct.c_void_p * count)(*(s._handle for s in snapshots.values()))
        self._wait_for_inputs()
        self._check(
            self._lib.mrl_gpu_restore(
                self._handle, ids, handles, count, self.observations.data_ptr()
            )
        )
        ended = torch.as_tensor(list(snapshots), device=self.device)
        self._terminated[ended] = 0
        self._truncated[ended] = 0
        return self.observations

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.mrl_gpu_destroy(self._handle)
            self._handle = None
        if getattr(self, "_mirror", None) is not None:
            self._mirror.close()
            self._mirror = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class HostGpuBatchEnv:
    """A `GpuBatchEnv` with the NumPy surface of `BatchEnv`, for code written for it.

    Observations and results are copied to host arrays. `restore` calls are queued and
    applied together, in one launch, before anything reads or steps the batch.
    """

    has_fast_rollout = True
    obs_dim, action_dim = OBS_DIM, ACTION_DIM

    def __init__(self, level, num_envs, variant="", seed=0, library=None, **loadout):
        self._gpu = GpuBatchEnv(
            level, num_envs, variant=variant, seed=seed, library=library, **loadout
        )
        self.num_envs, self.library = self._gpu.num_envs, self._gpu.library
        self.level, self.variant = Path(self._gpu.level), variant
        self.library_path, self.character = self.library, self._gpu.character
        self.secondary_nozzle = self._gpu.secondary_nozzle
        self._frames = None
        self._observations = np.empty((self.num_envs, OBS_DIM), np.float32)
        self.rewards = np.zeros(self.num_envs, np.float32)
        self.terminated = np.zeros(self.num_envs, bool)
        self.truncated = np.zeros(self.num_envs, bool)
        self._pending = {}
        self._rays = None
        self._ended = None
        self._fetch()

    def _fetch(self):
        torch.from_numpy(self._observations).copy_(self._gpu.observations)

    def _flush(self):
        if self._pending:
            pending, self._pending = self._pending, {}
            self._forget(pending)
            self._gpu.restore_many(pending)
            ids = list(pending)
            self.rewards[ids] = 0
            self.terminated[ids] = False
            self.truncated[ids] = False
            self._fetch()

    def _forget(self, pending):
        for snapshot in pending.values():
            snapshot._waiting.discard(self)

    @property
    def observations(self):
        self._flush()
        return self._observations

    def reset(self, seed=0):
        self._forget(self._pending)
        self._pending.clear()
        self._gpu.reset(seed)
        self.terminated[:] = False
        self.truncated[:] = False
        self._fetch()
        return self._observations, {}

    def set_characters(self, characters):
        self._flush()
        self._gpu.set_characters(characters)
        self._fetch()
        return self._observations

    def reset_done(self, mask, seed=0):
        self._flush()
        mask = np.asarray(mask).astype(bool)
        self._gpu.reset_done(torch.from_numpy(mask.copy()), seed)
        self.terminated[mask] = False
        self.truncated[mask] = False
        self._fetch()
        return self._observations, {}

    def step_repeat(self, first, held, repeat, ground_crouch=False):
        self._flush()
        _, reward, terminated, truncated = self._gpu.step_repeat(
            np.ascontiguousarray(first, np.float32),
            np.ascontiguousarray(held, np.float32),
            repeat,
            ground_crouch,
        )
        self.rewards[:] = reward.cpu().numpy()
        self.terminated[:] = terminated.cpu().numpy()
        self.truncated[:] = truncated.cpu().numpy()
        # Trainers ask for the state of each episode that ended: fetch them together.
        self._ended = np.flatnonzero(self.terminated | self.truncated)
        self._fetch()
        return self._observations, self.rewards, self.terminated, self.truncated, {}

    def step(self, actions):
        return self.step_repeat(actions, actions, 1)

    @property
    def observations_tensor(self):
        """`observations` left on the GPU; the tensor is overwritten by the next call."""
        self._flush()
        return self._gpu.observations

    def sense_body_tensor(self, directions=None, max_distance=20.0):
        """`sense_body` left on the GPU; the tensor is overwritten by the next call."""
        self._flush()
        rays = self._rays
        if rays is not None and directions is not None and rays.shape[1] != len(directions):
            rays = None
        self._rays = self._gpu.sense_body(directions, max_distance, rays)
        return self._rays

    def sense_body(self, directions=None, max_distance=20.0, out=None):
        rays = self.sense_body_tensor(directions, max_distance)
        if out is None:
            return rays.cpu().numpy()
        torch.from_numpy(out).copy_(rays)
        return out

    sense = sense_body

    def render_tensor(self, width=64, height=64, channels=1, **camera):
        """`render` left on the GPU; the tensor is overwritten by the next call."""
        self._flush()
        shape = (self.num_envs, int(height), int(width), int(channels))
        frames = self._frames
        if frames is not None and tuple(frames.shape) != shape:
            frames = None
        self._frames = self._gpu.render(width, height, channels, out=frames, **camera)
        return self._frames

    def collide_groups(self, group_size: int, radius: float = 0.45, restitution: float = 0.35):
        self._flush()
        self._gpu.collide_groups(group_size, radius, restitution)
        self._fetch()
        return self._observations

    def state_features(self, out=None):
        self._flush()
        return self._copy(self._gpu.state_features(), out)

    def avatar_features(self, out=None):
        self._flush()
        return self._copy(self._gpu.avatar_features(), out)

    @staticmethod
    def _copy(tensor, out):
        if out is None:
            return tensor.cpu().numpy()
        torch.from_numpy(out).copy_(tensor)
        return out

    def render(self, width=64, height=64, channels=1, *, out=None, **camera):
        """`BatchEnv.render`, drawn on the GPU and copied to a host array."""
        frames = self.render_tensor(width, height, channels, **camera)
        shape = tuple(frames.shape)
        if (
            out is None
            or out.shape != shape
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            out = np.empty(shape, np.uint8)
        torch.from_numpy(out).copy_(frames)
        return out

    def snapshot(self, index=0):
        self._flush()
        return self._gpu.snapshot(index)

    def restore(self, snapshot, mask=None):
        self._gpu._check_snapshot(snapshot)
        if mask is not None and np.shape(mask) != (self.num_envs,):
            raise ValueError("Invalid restore mask shape")
        ids = np.arange(self.num_envs) if mask is None else np.flatnonzero(mask)
        for index in ids:
            self._pending[int(index)] = snapshot
        if len(ids):
            snapshot._waiting.add(self)

    def state(self, index=0):
        self._flush()
        if self._ended is not None and index in self._ended:
            self._gpu.prefetch(self._ended)
            self._ended = None
        return self._gpu.state(index)

    def close(self):
        self._forget(self._pending)
        self._pending.clear()
        self._gpu.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def batch_env(level, variant="", num_envs=1, seed=0, *, gpu=False, **options):
    """`BatchEnv`, or with `gpu=True` the GPU batch behind the same NumPy surface."""
    if gpu:
        return HostGpuBatchEnv(level, num_envs, variant=variant, seed=seed, **options)
    return BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed, **options)
