"""Optional single-environment libsm64 movement reference, separate from Rust.

Uses the user's US ROM at runtime. Native calls share mutable globals, so one
world is allowed per process and calls are serialized. This is SM64's ported
movement on imported STATIC collision, not the complete original game runtime.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading

import numpy as np


_OWNER = threading.Lock()
_CALLS = threading.RLock()
_US_SHA1 = "9bef1128717f958171a4afac3ed78ee2bb4e86ce"
_ROOT = Path(__file__).resolve().parents[2]


class _Surface(ct.Structure):
    _fields_ = [("type", ct.c_int16), ("force", ct.c_int16), ("terrain", ct.c_uint16),
                ("vertices", (ct.c_int32 * 3) * 3)]


class _Inputs(ct.Structure):
    _fields_ = [(name, ct.c_float) for name in ("camLookX", "camLookZ", "stickX", "stickY")] + [
        (name, ct.c_uint8) for name in ("buttonA", "buttonB", "buttonZ")]


class _State(ct.Structure):
    _fields_ = [("position", ct.c_float * 3), ("velocity", ct.c_float * 3),
        ("faceAngle", ct.c_float), ("forwardVelocity", ct.c_float), ("health", ct.c_int16),
        ("action", ct.c_uint32), ("animID", ct.c_int32), ("animFrame", ct.c_int16),
        ("flags", ct.c_uint32), ("particleFlags", ct.c_uint32), ("invincTimer", ct.c_int16)]


class _Geometry(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_float)) for name in ("position", "normal", "color", "uv")] + [
        ("numTrianglesUsed", ct.c_uint16)]


class _Transform(ct.Structure):
    _fields_ = [("position", ct.c_float * 3), ("eulerRotation", ct.c_float * 3)]


class _SurfaceObject(ct.Structure):
    _fields_ = [("transform", _Transform), ("surfaceCount", ct.c_uint32), ("surfaces", ct.POINTER(_Surface))]


def _rotation(angles):
    x, y, z = (float(v) for v in angles)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def _active(item, variant):
    return not item.get("variants") or variant in item["variants"]


def _surfaces(level, variant, source, *, allow_empty=False):
    codes = {"SURFACE_DEFAULT": 0, "SURFACE_BURNING": 1, "SURFACE_DEATH_PLANE": 10}
    header = source / "src/decomp/include/surface_terrains.h"
    if header.is_file():
        for name, value in re.findall(r"^#define\s+(SURFACE_\w+)\s+(0x[0-9A-Fa-f]+|\d+)\b", header.read_text(), re.M):
            codes[name] = int(value, 0)
    triangles, kinds = [], []
    for mesh in level.get("meshes", []):
        if not _active(mesh, variant):
            continue
        if mesh.get("motion"):
            raise ValueError("libsm64 reference currently requires STATIC meshes; use ttc_sm64_static.json")
        points = np.asarray(mesh["vertices"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid reference mesh vertices")
        points = points @ _rotation(mesh.get("rotation", [0, 0, 0])).T + np.asarray(mesh.get("position", [0, 0, 0]))
        for index, ids in enumerate(mesh["triangles"]):
            if len(ids) != 3 or any(type(i) is not int or not 0 <= i < len(points) for i in ids):
                raise ValueError("Invalid reference mesh triangle index")
            triangles.append(points[ids])
            label = mesh.get("surfaces", [])[index] if mesh.get("surfaces") else "SURFACE_DEFAULT"
            kinds.append(codes.get(label, 0))
    # Analytic boxes provide useful authored control fixtures; moving primitives
    # and spheres are rejected rather than silently freezing or approximating.
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1],
                        [-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)
    for platform in level.get("platforms", []):
        if not _active(platform, variant):
            continue
        if platform.get("motion") or platform.get("shape", "box") != "box":
            raise ValueError("libsm64 reference supports static boxes/meshes only")
        points = corners * np.asarray(platform["size"]) / 2
        points = points @ _rotation(platform.get("rotation", [0, 0, 0])).T + np.asarray(platform["position"])
        for ids in faces:
            triangles.append(points[[ids[0], ids[2], ids[1]]])
            kinds.append(0)
    if not triangles and not allow_empty:
        raise ValueError("Reference level contains no supported collision triangles")
    result = (_Surface * len(triangles))()
    for surface, triangle, kind in zip(result, triangles, kinds):
        quantized = np.rint(triangle * 100)
        if not np.isfinite(quantized).all() or np.abs(quantized).max() > 2147483647:
            raise ValueError("Collision coordinate outside libsm64 int32 range")
        surface.type, surface.force, surface.terrain = kind, 0, 0
        for i in range(3):
            for j in range(3):
                surface.vertices[i][j] = int(quantized[i, j])
    return result


def _motion_pose(item, time):
    position = np.asarray(item.get("position", [0, 0, 0]), dtype=np.float64)
    rotation = _rotation(item.get("rotation", [0, 0, 0]))
    motion = item.get("motion")
    if not motion:
        return position, rotation
    if motion.get("ttc"):
        raise ValueError("Ported TTC motion requires the native mechanism clock")
    path = np.asarray(motion.get("path", []), dtype=np.float64)
    path_speed = float(motion.get("path_speed", 0))
    if len(path) >= 2 and path_speed > 0:
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cumulative = np.concatenate(([0], np.cumsum(lengths)))
        length = cumulative[-1]
        offset = np.asarray(motion.get("path_offset", [0, 0, 0]))
        if length < 1e-6:
            position = path[0] + offset
        else:
            distance = (time * path_speed + float(motion.get("path_phase", 0))) % (length if motion.get("path_loop", False) else 2 * length)
            if not motion.get("path_loop", False) and distance > length:
                distance = 2 * length - distance
            index = max(1, min(len(path) - 1, int(np.searchsorted(cumulative, distance, side="right"))))
            fraction = np.clip((distance - cumulative[index - 1]) / max(1e-8, lengths[index - 1]), 0, 1)
            position = path[index - 1] * (1 - fraction) + path[index] * fraction + offset
    axis = np.asarray(motion.get("axis", [0, 1, 0]), dtype=np.float64)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(axis).all() or norm < 1e-8:
        raise ValueError("Invalid reference motion axis")
    axis = axis / norm
    phase = float(motion.get("speed", 0)) * time + float(motion.get("phase", 0))
    kind = motion.get("kind")
    if kind in ("rotate", "swing"):
        angle = float(motion.get("amplitude", 0)) * math.sin(phase) if kind == "swing" else phase
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        r = np.eye(3) * math.cos(angle) + (1 - math.cos(angle)) * np.outer(axis, axis) + math.sin(angle) * skew
        rotation = r @ rotation
    elif kind == "ping_pong":
        position = position + axis * float(motion.get("amplitude", 0)) * math.sin(phase)
    else:
        raise ValueError(f"Unsupported libsm64 motion kind: {kind}")
    if not np.isfinite(position).all() or not np.isfinite(rotation).all():
        raise ValueError("Non-finite reference motion pose")
    return position, rotation


def _clock_angles(item, rotation):
    """The three angles a Tick Tock Clock mechanism has in the game, which past a quarter turn no matrix tells."""
    rest = _rotation(item.get("rotation", [0, 0, 0]))
    turned = rest.T @ rotation
    axis = rest.T @ np.asarray(item["motion"]["axis"], dtype=np.float64)
    part = int(np.argmax(np.abs(axis)))
    up, over = (part + 1) % 3, (part + 2) % 3
    angles = [0.0, math.atan2(rest[0, 2], rest[2, 2]), 0.0]
    angles[part] += math.atan2(turned[over, up], turned[up, up])
    return angles


def _native_transform(position, rotation, item=None):
    # libsm64's public API takes degrees, negates them into SM64 angles, then
    # constructs Ry * Rx * Rz. Decompose our matrix into that convention.
    x = math.atan2(-rotation[1, 2], math.hypot(rotation[0, 2], rotation[2, 2]))
    if item is not None and (item.get("motion") or {}).get("ttc"):
        x, y, z = _clock_angles(item, rotation)
    elif abs(math.cos(x)) > 1e-7:
        y, z = math.atan2(rotation[0, 2], rotation[2, 2]), math.atan2(rotation[1, 0], rotation[1, 1])
    else:
        y, z = math.atan2(-rotation[2, 0], rotation[0, 0]), 0.0
    # The mechanisms stand on whole angles and on fractions of a unit that metres lose the last bits of. libsm64
    # cuts angles and moved corners to whole numbers: a hair less than the true value would be one less.
    turns = [(round(a / math.pi * 32768) + 0x8000) % 0x10000 - 0x8000 for a in (x, y, z)]
    return _Transform((ct.c_float * 3)(*(round(float(v) * 100 * 512) / 512 for v in position)),
                      (ct.c_float * 3)(*[-(t + math.copysign(.25, t) if t else 0) * 180 / 32768 for t in turns]))


# libsm64 / decompilation action ids (include/sm64.h).
ACT_GROUND_POUND = 0x008008A9
ACT_GROUND_POUND_LAND = 0x0080023C
_CONTACT = .6  # body radius used by the Python collection rules (as in the existing coin checks)


def _requirements_met(requires, coins, red_coins, stars, waypoints):
    return (coins >= requires.get("coins", 0) and red_coins >= requires.get("red_coins", 0)
            and stars >= requires.get("stars", 0) and not requires.get("enemy_kills", 0)
            and waypoints >= requires.get("waypoints", 0))


class SM64Reference:
    """One serialized native world. Actions: stick_x, stick_y, A, Z, and B in a level with ``n64_body``.

    state() returns Mario's FEET in meters and velocity in meters/second. SM64
    reference geometry buffers are reused; no display, audio or renderer opens.
    """
    def __init__(self, level, rom, variant="", *, library=None):
        self._owns_global = False
        self._initialized = False
        self._mario = -1
        self._dynamic = []
        self._dynamic_specs = []
        self._ttc_clock = None
        self._ttc_poses = {}
        self._closed = True
        self.level_path = Path(level).resolve()
        self.level = json.loads(self.level_path.read_text(encoding="utf8"))
        self._reads_b = bool((self.level.get("player_physics") or {}).get("n64_body"))
        if self.level.get("physics_profile", "mario64") not in ("mario64", "mario64_ds"):
            raise ValueError("libsm64 reference is an SM64 controller; Galaxy gravity/profiles are unsupported")
        if self.level.get("gravity_fields"):
            raise ValueError("libsm64 reference does not support regional/arbitrary gravity")
        variants = {v["id"]: v for v in self.level.get("variants", [])}
        self.variant = variant or self.level.get("default_variant", "")
        if self.variant and self.variant not in variants:
            raise ValueError("Unknown reference variant")
        self.variant_data = variants.get(self.variant, {})
        if self.variant_data.get("spawn") is not None and self.variant_data.get("spawn_waypoint") is not None:
            raise ValueError("Reference variant spawn and spawn_waypoint are mutually exclusive")
        self.spawn_waypoint = None
        if self.variant_data.get("spawn_waypoint") is not None:
            waypoint_id = self.variant_data["spawn_waypoint"]
            self.spawn_waypoint = next((item for item in self.level.get("waypoints", [])
                                        if item.get("id") == waypoint_id and item.get("spawn") and _active(item, self.variant)), None)
            if self.spawn_waypoint is None:
                raise ValueError("spawn_waypoint must reference an active spawn waypoint")
            self.spawn = {"position": self.spawn_waypoint["position"], "yaw": self.spawn_waypoint.get("yaw", 0)}
        else:
            self.spawn = self.variant_data.get("spawn") or self.level["spawn"]
        self.bounds = np.asarray([self.level["bounds"]["min"], self.level["bounds"]["max"]], dtype=np.float64)
        if self.bounds.shape != (2, 3) or not np.isfinite(self.bounds).all() or not (self.bounds[0] < self.bounds[1]).all():
            raise ValueError("Reference level bounds must be finite ordered vectors")
        if not np.isfinite(self.spawn["position"]).all():
            raise ValueError("Reference spawn must be finite")
        self.rom_path = Path(rom).resolve()
        raw = self.rom_path.read_bytes()
        self.rom_sha1 = hashlib.sha1(raw).hexdigest()
        if len(raw) != 8388608 or self.rom_sha1 != _US_SHA1:
            raise ValueError("libsm64 requires the supported original US .z64 ROM (SHA1 9bef1128...)")
        filename = "libsm64.dll" if sys.platform == "win32" else "libsm64.dylib" if sys.platform == "darwin" else "libsm64.so"
        self.library_path = Path(library or os.environ.get("LIBSM64_LIBRARY", _ROOT / "local_assets/libsm64/dist" / filename)).resolve()
        if not self.library_path.is_file():
            raise FileNotFoundError("Build optional reference library: python tools/build_libsm64.py --fetch")
        if not _OWNER.acquire(blocking=False):
            raise RuntimeError("libsm64 allows one reference world per process; use separate processes for independent worlds")
        self._owns_global = True
        try:
            self.lib = ct.CDLL(str(self.library_path))
            self.lib.sm64_global_init.argtypes = [ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_uint8)]
            self.lib.sm64_global_init.restype = None
            self.lib.sm64_global_terminate.argtypes, self.lib.sm64_global_terminate.restype = [], None
            self.lib.sm64_static_surfaces_load.argtypes = [ct.POINTER(_Surface), ct.c_uint32]
            self.lib.sm64_static_surfaces_load.restype = None
            self.lib.sm64_mario_create.argtypes, self.lib.sm64_mario_create.restype = [ct.c_float] * 3, ct.c_int32
            self.lib.sm64_mario_delete.argtypes, self.lib.sm64_mario_delete.restype = [ct.c_int32], None
            self.lib.sm64_mario_tick.argtypes = [ct.c_int32, ct.POINTER(_Inputs), ct.POINTER(_State), ct.POINTER(_Geometry)]
            self.lib.sm64_mario_tick.restype = None
            self.lib.sm64_surface_object_create.argtypes, self.lib.sm64_surface_object_create.restype = [ct.POINTER(_SurfaceObject)], ct.c_uint32
            self.lib.sm64_surface_object_move.argtypes, self.lib.sm64_surface_object_move.restype = [ct.c_uint32, ct.POINTER(_Transform)], None
            self.lib.sm64_surface_object_delete.argtypes, self.lib.sm64_surface_object_delete.restype = [ct.c_uint32], None
            self._rom = (ct.c_uint8 * len(raw)).from_buffer_copy(raw)
            self._texture = (ct.c_uint8 * (4 * 704 * 64))()
            self._arrays = [(ct.c_float * count)() for count in (1024 * 9, 1024 * 9, 1024 * 9, 1024 * 6)]
            self._geometry = _Geometry(*(ct.cast(a, ct.POINTER(ct.c_float)) for a in self._arrays), 0)
            self._state = _State()
            self._input = _Inputs(0, 1, 0, 0, 0, 0, 0)
            source = self.library_path.parents[1]
            self.unsupported_surface_velocity = []
            static_level = {"meshes": [], "platforms": []}
            for key in ("meshes", "platforms"):
                for item in self.level.get(key, []):
                    if not _active(item, self.variant):
                        continue
                    motion = item.get("motion") or {}
                    belt = (motion.get("ttc") or {}).get("actor") == "treadmill"
                    if belt or any(item.get("surface_velocity", [0, 0, 0])):
                        self.unsupported_surface_velocity.append(item.get("id", "unnamed"))
                    if item.get("motion"):
                        if not item["motion"].get("ttc"):
                            _motion_pose(item, 0)  # Validate analytic motion before a native call.
                        local = dict(item, position=[0, 0, 0], rotation=[0, 0, 0])
                        local.pop("motion", None)
                        surfaces = _surfaces({key: [local]}, self.variant, source)
                        self._dynamic_specs.append((item, surfaces))
                    else:
                        static_level[key].append(item)
            ported = [item for item, _ in self._dynamic_specs if item["motion"].get("ttc")]
            if ported:
                from .kinematics import TtcMotionClock
                self._ttc_clock = TtcMotionClock(ported, self.variant_data.get("time_scale", 1))
                self._ttc_poses = self._ttc_clock.poses()
            self._surfaces = _surfaces(static_level, self.variant, source, allow_empty=True)
            if not len(self._surfaces) and not self._dynamic_specs:
                raise ValueError("Reference level contains no collision geometry")
            with _CALLS:
                self.lib.sm64_global_init(self._rom, self._texture)
                self._initialized = True
                self.lib.sm64_static_surfaces_load(self._surfaces, len(self._surfaces))
                self._closed = False
                self.reset()
        except BaseException:
            self.close()
            raise

    def reset(self, *, _preserve_clock=False):
        with _CALLS:
            if self._closed:
                raise RuntimeError("Reference world is closed")
            keep_steps = self.steps if _preserve_clock else 0
            if self._mario >= 0:
                self.lib.sm64_mario_delete(self._mario)
                self._mario = -1
            for object_id in self._dynamic:
                self.lib.sm64_surface_object_delete(object_id)
            self._dynamic = []
            if self._ttc_clock is not None and not _preserve_clock:
                self._ttc_poses = self._ttc_clock.reset()
            for item, surfaces in self._dynamic_specs:
                position, rotation = self._reference_pose(item, keep_steps / 30 * self.variant_data.get("time_scale", 1))
                obj = _SurfaceObject(_native_transform(position, rotation, item), len(surfaces), surfaces)
                object_id = self.lib.sm64_surface_object_create(ct.byref(obj))
                if object_id == 0xFFFFFFFF:
                    raise RuntimeError("libsm64 failed to create dynamic collision object")
                self._dynamic.append(object_id)
            position = np.asarray(self.spawn["position"], dtype=np.float64).copy()
            position[1] -= .55  # Framework import's center -> original Mario feet.
            self._mario = self.lib.sm64_mario_create(*(float(v * 100) for v in position))
            if self._mario < 0:
                raise RuntimeError("libsm64 could not create Mario: no supported floor below the spawn")
            self._input = _Inputs(0, 1, 0, 0, 0, 0, 0)
            self.lib.sm64_mario_tick(self._mario, ct.byref(self._input), ct.byref(self._state), ct.byref(self._geometry))
            self.steps = keep_steps
            return self.state()

    def respawn(self, spawn):
        steps = self.steps
        original_spawn = self.spawn
        self.spawn = spawn
        try:
            self.reset(_preserve_clock=True)
            self.steps = steps
            return self.state()
        finally:
            self.spawn = original_spawn

    def tick(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (5,) or not np.isfinite(action).all():
            raise ValueError("Reference action must contain five finite numbers")
        action = np.clip(action, -1, 1)
        with _CALLS:
            if self._closed:
                raise RuntimeError("Reference world is closed")
            self._input.stickX, self._input.stickY = float(action[0]), float(action[1])
            self._input.buttonA, self._input.buttonZ = int(action[2] > .5), int(action[3] > .5)
            self._input.buttonB = int(self._reads_b and action[4] > .5)
            mechanism_time = (self.steps + 1) / 30 * self.variant_data.get("time_scale", 1)
            if self._ttc_clock is not None:
                self._ttc_poses = self._ttc_clock.step()
            for object_id, (item, _) in zip(self._dynamic, self._dynamic_specs):
                position, rotation = self._reference_pose(item, mechanism_time)
                transform = _native_transform(position, rotation, item)
                self.lib.sm64_surface_object_move(object_id, ct.byref(transform))
            self.lib.sm64_mario_tick(self._mario, ct.byref(self._input), ct.byref(self._state), ct.byref(self._geometry))
            self.steps += 1
            state = self.state()
            if not np.isfinite(state["position"] + state["velocity"]).all():
                raise RuntimeError("libsm64 returned non-finite state")
            return state

    def _reference_pose(self, item, time):
        return self._ttc_poses[item["id"]] if item["motion"].get("ttc") else _motion_pose(item, time)

    def motion_poses(self):
        """Debug/calibration poses; a separate Rust clock drives ported TTC actors."""
        with _CALLS:
            time = self.steps / 30 * self.variant_data.get("time_scale", 1)
            return {item.get("id", f"dynamic_{index}"): tuple(value.copy() for value in self._reference_pose(item, time))
                    for index, (item, _) in enumerate(self._dynamic_specs)}

    def state(self):
        with _CALLS:
            return {"position": [float(x) * .01 for x in self._state.position],
                "velocity": [float(x) * .3 for x in self._state.velocity], "face_angle": float(self._state.faceAngle),
                "health_raw": int(self._state.health), "health": max(0, int(self._state.health) >> 8),
                "action": int(self._state.action), "animation": int(self._state.animID), "animation_frame": int(self._state.animFrame),
                "steps": self.steps, "time": self.steps / 30, "geometry_triangles": int(self._geometry.numTrianglesUsed),
                "position_reference": "feet", "backend": "libsm64_reference", "variant": self.variant,
                "dynamic_objects": len(self._dynamic), "unsupported_surface_velocity": self.unsupported_surface_velocity,
                "mechanism_backend": "native_ttc_clock" if self._ttc_clock is not None else "analytic"}

    def close(self):
        with _CALLS:
            if self._initialized:
                self.lib.sm64_global_terminate()
                self._initialized = False
            self._closed = True
            self._mario = -1
            self._dynamic = []
            if self._ttc_clock is not None:
                self._ttc_clock.close()
                self._ttc_clock = None
            if self._owns_global:
                self._owns_global = False
                _OWNER.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


try:
    import gymnasium as _gym
except ImportError:
    _gym = None


class SM64ReferenceEnv(_gym.Env if _gym else object):
    """Optional Gymnasium adapter with Python collection objectives, no enemies.

    Its 64-value observations have their own documented layout and are NOT
    interchangeable with checkpoints trained against the Rust observation ABI.
    """
    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(self, level, rom, variant="", *, library=None):
        if _gym is None:
            raise ImportError("Install Gymnasium: pip install -e 'python[gym]'")
        super().__init__()
        self.native = SM64Reference(level, rom, variant, library=library)
        self.action_space = _gym.spaces.Box(-1, 1, (5,), dtype=np.float32)
        self.observation_space = _gym.spaces.Box(-np.inf, np.inf, (64,), dtype=np.float32)
        self._collectibles = [x for x in self.native.level.get("collectibles", []) if _active(x, self.native.variant)]
        self._switches = [x for x in self.native.level.get("switches", []) if _active(x, self.native.variant)]
        self._breakables = [x for x in self.native.level.get("breakables", []) if _active(x, self.native.variant)]
        self._waypoints = [x for x in self.native.level.get("waypoints", []) if _active(x, self.native.variant)]
        self._ordered_waypoints = [x for x in self._waypoints if x.get("ordered")]
        self.reset()

    def _snapshot(self, state):
        next_waypoint = (self._ordered_waypoints[self.next_waypoint]["id"]
                         if self.next_waypoint < len(self._ordered_waypoints) else None)
        snapshot = dict(state)
        snapshot.update(spawned_collectibles=sorted(self.spawned), expired_collectibles=sorted(self.expired),
                        collectible_positions={k: list(map(float, v)) for k, v in self.collectible_positions.items() if k in self.spawned},
                        activated_switches=sorted(self.activated_switches), broken_breakables=sorted(self.broken_breakables))
        snapshot.update(waypoints=sorted(self.visited_waypoints), next_waypoint=next_waypoint,
                        respawn_waypoint=self.respawn_waypoint.get("id") if self.respawn_waypoint else None,
                        deaths=self.deaths)
        return snapshot

    def _observation(self, state):
        obs = np.zeros(64, dtype=np.float32)
        obs[:3], obs[3:6] = np.asarray(state["position"]) / 100, np.asarray(state["velocity"]) / 20
        obs[6:12] = [math.sin(state["face_angle"]), math.cos(state["face_angle"]), state["health"] / 8,
                      self.coins / 100, self.red_coins / 8, self.stars]
        if self.next_waypoint < len(self._ordered_waypoints):
            target = self._ordered_waypoints[self.next_waypoint]
        else:
            remaining = [c for c in self._collectibles if c["id"] in self.spawned and c["id"] not in self.collected]
            target = min(remaining, key=lambda c: np.linalg.norm(self.collectible_positions[c["id"]] - state["position"])) if remaining else None
        if target is not None:
            where = self.collectible_positions.get(target["id"], target["position"])
            obs[12:15] = (np.asarray(where) - state["position"]) / 100
        obs[15] = self.native.steps / max(1, self.native.level.get("max_steps", 7200))
        return obs

    def _info(self, state):
        return {"state": self._snapshot(state), "success": self.success, "coins": self.coins, "stars": self.stars,
                "unsupported": ["original enemies/interactions", "original clock behavior state machines", "conveyor surface velocity",
                                "original mission scripts", "Galaxy gravity"],
                "reset_warmup_native_frames": 1}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state = self.native.reset()
        self.coins = self.red_coins = self.stars = 0
        self.collected, self.success, self.terminated, self.truncated = set(), False, False, False
        self.visited_waypoints = set()
        self.next_waypoint = 0
        self.respawn_waypoint = None
        self.deaths = 0
        # Collectibles without a `spawn` rule are visible from the start (legacy,
        # even when locked); with a rule they are dormant until it fires.
        self.spawned = {c["id"] for c in self._collectibles if not c.get("spawn")}
        self.collectible_positions = {c["id"]: np.asarray(c["position"], dtype=np.float64) for c in self._collectibles}
        self.ttl, self.expired = {}, set()
        self.activated_switches, self.broken_breakables = set(), set()
        spawn_waypoint = self.native.spawn_waypoint
        if spawn_waypoint is not None:
            ordered_ids = [item["id"] for item in self._ordered_waypoints]
            if spawn_waypoint["id"] in ordered_ids:
                position = ordered_ids.index(spawn_waypoint["id"])
                self.visited_waypoints.update(ordered_ids[:position + 1])
                self.next_waypoint = position + 1
            else:
                self.visited_waypoints.add(spawn_waypoint["id"])
            if spawn_waypoint.get("respawn"):
                self.respawn_waypoint = dict(spawn_waypoint)
        self._last_state = self._snapshot(state)
        return self._observation(state), self._info(state)

    def step(self, action):
        if self.terminated or self.truncated:
            return self._observation(self._last_state), 0.0, self.terminated, self.truncated, self._info(self._last_state)
        state = self.native.tick(action)
        reward = -.001
        center = np.asarray(state["position"]) + [0, .8, 0]
        for waypoint in self._waypoints:
            if waypoint["id"] in self.visited_waypoints:
                continue
            if waypoint.get("ordered") and (self.next_waypoint >= len(self._ordered_waypoints) or self._ordered_waypoints[self.next_waypoint]["id"] != waypoint["id"]):
                continue
            if np.linalg.norm(center - np.asarray(waypoint["position"])) > waypoint.get("radius", .5) + .6:
                continue
            self.visited_waypoints.add(waypoint["id"])
            reward += waypoint.get("reward", 0)
            if waypoint.get("ordered"):
                self.next_waypoint += 1
            if waypoint.get("respawn"):
                self.respawn_waypoint = dict(waypoint)
        # Same order as the Rust core: pound interactions, requirement spawns,
        # collection, then requirement spawns again so crossing a threshold can
        # spawn and collect within a single action.
        self._interact(state, center)
        self._spawn_by_requirements(center)
        reward += self._collect(center, requirement_spawns=False)
        if not self.success:
            self._spawn_by_requirements(center)
            reward += self._collect(center, requirement_spawns=True)
        self._advance_timers()
        position = np.asarray(state["position"])
        self.terminated = self.success or state["health_raw"] < 0x100 or bool((position < self.native.bounds[0]).any() or (position > self.native.bounds[1]).any())
        if self.terminated and not self.success and self.respawn_waypoint is not None:
            state = self.native.respawn(self.respawn_waypoint)
            self.terminated = False
            self.deaths += 1
            reward -= 5
        self.truncated = not self.terminated and self.native.steps >= self.native.level.get("max_steps", 7200)
        self._last_state = self._snapshot(state)
        return self._observation(state), reward, self.terminated, self.truncated, self._info(state)

    def _spawn(self, item, source_position, center):
        rule = item.get("spawn") or {}
        iid = item["id"]
        if iid in self.spawned or iid in self.collected or iid in self.expired:
            return
        at = rule.get("at", "authored")
        if at == "player":
            self.collectible_positions[iid] = np.asarray(center, dtype=np.float64)
        elif at == "source":
            self.collectible_positions[iid] = np.asarray(source_position, dtype=np.float64)
        else:
            self.collectible_positions[iid] = np.asarray(item["position"], dtype=np.float64)
        self.collectible_positions[iid] = self.collectible_positions[iid] + np.asarray(
            rule.get("offset", [0, 0, 0]), dtype=np.float64
        )
        self.spawned.add(iid)
        if rule.get("lifetime_steps", 0) > 0:
            self.ttl[iid] = int(rule["lifetime_steps"])

    def _spawn_by_requirements(self, center):
        for item in self._collectibles:
            if (item.get("spawn") or {}).get("trigger") == "requirements" and item["id"] not in self.spawned \
                    and _requirements_met(item.get("requires", {}), self.coins, self.red_coins, self.stars, len(self.visited_waypoints)):
                self._spawn(item, None, center)

    def _spawn_from(self, trigger, source_id, source_position, center):
        for item in self._collectibles:
            rule = item.get("spawn") or {}
            if rule.get("trigger") == trigger and rule.get("source") == source_id:
                self._spawn(item, source_position, center)

    def _interact(self, state, center):
        """Ground-pound rules shared with the Rust core: switches need the landing
        impact, breakables break on contact during the dive or the landing."""
        action = state["action"]
        if action not in (ACT_GROUND_POUND, ACT_GROUND_POUND_LAND):
            return
        if action == ACT_GROUND_POUND_LAND:
            for switch in self._switches:
                if switch["id"] in self.activated_switches:
                    continue
                if np.linalg.norm(center - np.asarray(switch["position"])) > switch.get("radius", .5) + _CONTACT:
                    continue
                self.activated_switches.add(switch["id"])
                self._spawn_from("switch", switch["id"], switch["position"], center)
        for box in self._breakables:
            if box["id"] in self.broken_breakables:
                continue
            half = np.asarray(box["size"], dtype=np.float64) / 2
            offset = np.maximum(np.abs(center - np.asarray(box["position"])) - half, 0)
            if np.linalg.norm(offset) > _CONTACT:
                continue
            self.broken_breakables.add(box["id"])
            self._spawn_from("breakable", box["id"], box["position"], center)

    def _collect(self, center, *, requirement_spawns):
        """Collect spawned items; the two passes mirror the Rust core's ordering."""
        reward = 0.0
        for item in self._collectibles:
            iid = item["id"]
            is_requirement = (item.get("spawn") or {}).get("trigger") == "requirements"
            if is_requirement != requirement_spawns or iid not in self.spawned or iid in self.collected:
                continue
            if not _requirements_met(item.get("requires", {}), self.coins, self.red_coins, self.stars, len(self.visited_waypoints)):
                continue
            if np.linalg.norm(center - self.collectible_positions[iid]) > item.get("radius", .5) + .6:
                continue
            self.collected.add(iid)
            self.ttl.pop(iid, None)
            kind = item["kind"]
            if kind in ("coin", "red_coin"):
                self.coins += item.get("value", 1)
                self.red_coins += int(kind == "red_coin")
                reward += .1
            elif kind in ("star", "grand_star"):
                self.stars += 1
                reward += 10
                if not self.native.variant_data.get("goal_star") or iid == self.native.variant_data["goal_star"]:
                    self.success = True
        return reward

    def _advance_timers(self):
        for iid in list(self.ttl):
            if iid not in self.spawned or iid in self.collected:
                continue
            self.ttl[iid] -= 1
            if self.ttl[iid] <= 0:
                del self.ttl[iid]
                self.spawned.discard(iid)
                self.expired.add(iid)

    def close(self):
        self.native.close()
