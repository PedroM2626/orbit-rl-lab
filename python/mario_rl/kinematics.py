"""Native mesh poses and local gravity without per-frame JSON serialization."""

import copy
import ctypes as ct
import json
from pathlib import Path
import tempfile

import numpy as np

from .env import BatchEnv, NativeError


class NativeKinematics:
    def __init__(self, env):
        env._ensure_open()
        self.env = env
        lib = env._lib
        if not all(
            hasattr(lib, name)
            for name in (
                "mrl_motion_count",
                "mrl_motion_indices",
                "mrl_motion_poses",
                "mrl_sample_gravity",
            )
        ):
            raise NativeError(
                "Rebuild the native library to enable motion/gravity sampling"
            )
        f32 = np.ctypeslib.ndpointer(
            dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED")
        )
        u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.mrl_motion_count.argtypes = [ct.c_void_p]
        lib.mrl_motion_count.restype = ct.c_size_t
        lib.mrl_motion_indices.argtypes = [ct.c_void_p, u32, ct.c_size_t]
        lib.mrl_motion_indices.restype = ct.c_int
        lib.mrl_motion_poses.argtypes = [ct.c_void_p, f32, ct.c_size_t]
        lib.mrl_motion_poses.restype = ct.c_int
        lib.mrl_sample_gravity.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            f32,
            ct.c_size_t,
            f32,
        ]
        lib.mrl_sample_gravity.restype = ct.c_int
        self.count = int(lib.mrl_motion_count(env._handle))
        self.indices = np.empty(self.count, np.uint32)
        env._check(lib.mrl_motion_indices(env._handle, self.indices, self.count))
        self.indices.flags.writeable = False

    def motion_poses(self, out=None):
        self.env._ensure_open()
        shape = (self.env.num_envs, self.count, 7)
        if out is None:
            out = np.empty(shape, np.float32)
        self._output(out, shape)
        if np.shares_memory(out, self.env.observations):
            raise ValueError("Pose output must not alias observations")
        self.env._check(self.env._lib.mrl_motion_poses(self.env._handle, out, out.size))
        return out

    @staticmethod
    def _output(out, shape):
        if (
            out.shape != shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or not out.flags.aligned
        ):
            raise ValueError(
                f"Output must be writable contiguous float32 with shape {shape}"
            )

    def gravity(self, positions, index=0, out=None):
        self.env._ensure_open()
        if not 0 <= index < self.env.num_envs:
            raise IndexError(index)
        points = np.require(positions, dtype=np.float32, requirements=("C", "A"))
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) > 1_000_000
            or not np.isfinite(points).all()
        ):
            raise ValueError(
                "Gravity positions must have finite shape (count, 3), count <= 1,000,000"
            )
        if out is None:
            out = np.empty_like(points)
        self._output(out, points.shape)
        if np.shares_memory(out, points) or np.shares_memory(
            out, self.env.observations
        ):
            raise ValueError("Gravity output must not alias positions or observations")
        self.env._check(
            self.env._lib.mrl_sample_gravity(
                self.env._handle, index, points, len(points), out
            )
        )
        return out


def quaternion_rotation(q):
    x, y, z, w = map(float, q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class TtcMotionClock:
    """Run only ported TTC mechanism clocks alongside an external Mario controller.

    The proxy player stays far outside mechanism collision. No external Mario
    inputs or RL labels are generated; the original controller remains libsm64's.
    Full-game RNG actor order, culling and treadmill surface transport are not
    reproduced by this bridge.
    """

    def __init__(self, items, time_scale=1.0, library=None):
        self._directory = tempfile.TemporaryDirectory(prefix="mario-ttc-clock-")
        self.env = None
        self.ids = [item["id"] for item in items]
        meshes = copy.deepcopy(items)
        for item in meshes:
            item["variants"] = []
        document = {
            "schema_version": 1,
            "id": "ttc_motion_clock",
            "name": "External controller mechanism clock",
            "physics_profile": "mario64",
            "spawn": {"position": [1_000_000, 1_000_000, 1_000_000]},
            "bounds": {"min": [-2_000_000] * 3, "max": [2_000_000] * 3},
            "max_steps": 4294967295,
            "meshes": meshes,
            "variants": [{"id": "clock", "name": "Clock", "time_scale": time_scale}],
            "default_variant": "clock",
        }
        path = Path(self._directory.name) / "clock.json"
        path.write_text(json.dumps(document, allow_nan=False), encoding="utf8")
        try:
            self.env = BatchEnv(path, variant="clock", library=library)
            self.sampler = NativeKinematics(self.env)
            if self.sampler.indices.tolist() != list(range(len(items))):
                raise NativeError(
                    "TTC proxy mesh order differs from its source placements"
                )
            self._poses = np.empty((1, len(items), 7), np.float32)
            self._action = np.zeros((1, 5), np.float32)
        except BaseException:
            self.close()
            raise

    def poses(self):
        rows = self.sampler.motion_poses(self._poses)[0]
        return {
            name: (row[:3].copy(), quaternion_rotation(row[3:]))
            for name, row in zip(self.ids, rows)
        }

    def reset(self):
        self.env.reset(seed=0)
        return self.poses()

    def step(self):
        self.env.step(self._action)
        if self.env.terminated[0] or self.env.truncated[0]:
            raise NativeError("TTC mechanism proxy unexpectedly terminated")
        return self.poses()

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self._directory.cleanup()
