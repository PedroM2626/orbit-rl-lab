"""Software renderer for pixel observations (native rasterizer or NumPy, no window).

`PixelRenderer` draws a level from a chase camera behind the character: meshes, platforms, hazards, poles,
collectibles, enemies and hearts as flat-shaded triangles with a z-buffer and distance fog. Moving meshes are
drawn at the poses the simulator reports (`mesh_poses`), and collapsed or signal-gated meshes are hidden when
they are gone, so a policy sees what the simulation does. It is meant for experiments with visual agents, not
for good-looking video: use `tools/render_video.py` for that.

`PixelObservation` (a Gymnasium wrapper for `MarioEnv`) replaces the observation by a stack of frames.
The renderer reads the JSON snapshot of the native state at every step, so it is far slower than the vector
observation (see `docs/LEARNING.md` for measured numbers).
"""

from __future__ import annotations

import json
import math
import ctypes as ct
from pathlib import Path

import numpy as np

SKY = np.array([0.42, 0.6, 0.86])
COLORS = {
    "mesh": (0.55, 0.76, 0.5),
    "moving": (0.4, 0.58, 0.92),
    "danger": (0.9, 0.3, 0.2),
    "platform": (0.62, 0.64, 0.7),
    "hazard": (0.95, 0.35, 0.15),
    "coin": (1.0, 0.85, 0.2),
    "red_coin": (0.95, 0.2, 0.2),
    "blue_coin": (0.25, 0.5, 1.0),
    "purple_coin": (0.7, 0.35, 0.95),
    "star": (1.0, 0.95, 0.5),
    "enemy": (0.75, 0.25, 0.25),
    "pole": (0.85, 0.82, 0.7),
    "heart": (1.0, 0.45, 0.65),
    "player": (0.9, 0.25, 0.2),
    "other": (0.8, 0.8, 0.8),
    "cloud_flower": (0.95, 0.95, 1.0),
    "cloud": (0.88, 0.94, 1.0),
    "clone": (0.5, 0.22, 0.8),
    "water": (0.2, 0.55, 0.85),
    "refill": (0.2, 0.85, 1.0),
}
LIGHT = np.array([0.35, 0.8, 0.45]) / np.linalg.norm([0.35, 0.8, 0.45])


def quaternion_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def euler_xyz_matrix(rotation):
    """glam `EulerRot::XYZ`: the matrix is Rx * Ry * Rz applied to column vectors."""
    ax, ay, az = rotation
    cx, sx, cy, sy, cz, sz = (
        math.cos(ax),
        math.sin(ax),
        math.cos(ay),
        math.sin(ay),
        math.cos(az),
        math.sin(az),
    )
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


BOX_VERTICES = np.array(
    [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float
)
BOX_TRIANGLES = np.array(
    [
        [0, 1, 3],
        [0, 3, 2],
        [4, 6, 7],
        [4, 7, 5],
        [0, 4, 5],
        [0, 5, 1],
        [2, 3, 7],
        [2, 7, 6],
        [0, 2, 6],
        [0, 6, 4],
        [1, 5, 7],
        [1, 7, 3],
    ]
)


def octahedron(center, radius):
    c = np.asarray(center, dtype=float)
    top, bottom = c + [0, radius, 0], c - [0, radius, 0]
    ring = [
        c + [radius, 0, 0],
        c + [0, 0, radius],
        c - [radius, 0, 0],
        c - [0, 0, radius],
    ]
    out = []
    for i in range(4):
        out.append([top, ring[i], ring[(i + 1) % 4]])
        out.append([bottom, ring[(i + 1) % 4], ring[i]])
    return np.array(out)


def prism(base, height, radius, sides=6):
    base = np.asarray(base, dtype=float)
    angles = np.linspace(0, math.tau, sides, endpoint=False)
    ring = np.stack(
        [np.cos(angles) * radius, np.zeros(sides), np.sin(angles) * radius], axis=1
    )
    out = []
    for i in range(sides):
        a, b = ring[i], ring[(i + 1) % sides]
        out.append([base + a, base + b, base + b + [0, height, 0]])
        out.append([base + a, base + b + [0, height, 0], base + a + [0, height, 0]])
    return np.array(out)


def _active(entity, variant):
    variants = entity.get("variants") or []
    return not variants or variant in variants


def segment_triangles(start, end, radius):
    """A six-sided tube in world coordinates; end markers approximate the caps."""
    start, end = np.asarray(start), np.asarray(end)
    axis = end - start
    length = np.linalg.norm(axis)
    if length < 1e-8:
        return octahedron(start, radius)
    up = axis / length
    right = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1])
    right /= np.linalg.norm(right)
    matrix = np.stack([right, up, np.cross(right, up)], axis=1)
    return prism([0, 0, 0], length, radius) @ matrix.T + start


class PixelRenderer:
    def __init__(
        self,
        level,
        variant="",
        size=(64, 64),
        fov=75.0,
        distance=5.0,
        height=2.2,
        far=60.0,
        backend="auto",
        library=None,
    ):
        path = Path(level)
        self.level = json.loads(path.read_text(encoding="utf-8-sig"))
        if not variant:
            variant = (
                self.level.get("default_variant")
                or (self.level.get("variants") or [{"id": ""}])[0]["id"]
            )
        self.variant = variant
        self.width, self.height_px = int(size[1]), int(size[0])
        lens = (self.level.get("game_visuals") or {}).get("camera") or {}
        self.focal = 1.0 / math.tan(math.radians(lens.get("fov", fov)) / 2)
        self.distance, self.height, self.far = distance, height, far
        if backend not in ("auto", "native", "numpy", "cuda"):
            raise ValueError("Unknown pixel backend")
        self._gpu = None
        if backend == "cuda":
            from .gpu_raster import TorchRasterizer

            self._gpu = TorchRasterizer()
        self._native = None
        if backend not in ("numpy", "cuda"):
            try:
                from .env import _find_library

                self._native = ct.CDLL(str(_find_library(library)))
                self._native.mrl_rasterize.argtypes = [
                    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
                    np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
                    ct.c_size_t,
                    ct.c_size_t,
                    ct.c_size_t,
                    ct.c_float,
                    ct.c_float,
                    np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
                ]
                self._native.mrl_rasterize.restype = ct.c_int
            except (OSError, FileNotFoundError, AttributeError):
                self._native = None
                if backend == "native":
                    raise RuntimeError(
                        "Rebuild the native library for pixel rasterization"
                    )
        self.backend = (
            "cuda"
            if self._gpu is not None
            else "native" if self._native is not None else "numpy"
        )
        self._build()
        self._segment_cache = {}

    # ------------------------------------------------------------------ static scene
    def _build(self):
        level, variant = self.level, self.variant
        static, self.dynamic = [], []
        self.collectibles = [
            c for c in level.get("collectibles", []) if _active(c, variant)
        ]
        self.enemies = [e for e in level.get("enemies", []) if _active(e, variant)]
        self.hazards = [h for h in level.get("hazards", []) if _active(h, variant)]
        self.poles = [p for p in level.get("poles", []) if _active(p, variant)]
        self.hearts = [h for h in level.get("hearts", []) if _active(h, variant)]
        self.refills = [h for h in level.get("refills", []) if _active(h, variant)]
        self.clones = {
            c["id"]: c for c in level.get("clones", []) if _active(c, variant)
        }
        for mesh in level.get("meshes", []):
            if not _active(mesh, variant):
                continue
            vertices = np.asarray(mesh["vertices"], dtype=float).reshape(-1, 3)
            triangles = np.asarray(mesh["triangles"], dtype=int).reshape(-1, 3)
            surfaces = mesh.get("surfaces") or []
            colors = np.array(
                [
                    (
                        COLORS["danger"]
                        if any(
                            k in (surfaces[i] if i < len(surfaces) else "")
                            for k in ("DEATH", "BURNING", "DAMAGE")
                        )
                        else COLORS[
                            (
                                "moving"
                                if (mesh.get("motion") or mesh.get("assembly"))
                                else "mesh"
                            )
                        ]
                    )
                    for i in range(len(triangles))
                ]
            )
            if mesh.get("motion") or mesh.get("assembly") or (mesh.get("collapse") or {}).get("shrink_to", 1) < 1:
                self.dynamic.append(
                    {
                        "id": mesh["id"],
                        "vertices": vertices,
                        "triangles": triangles,
                        "colors": colors,
                        "position": np.array(
                            mesh.get("position", [0, 0, 0]), dtype=float
                        ),
                        "matrix": euler_xyz_matrix(mesh.get("rotation", [0, 0, 0])),
                        "require": mesh.get("require_signal"),
                        "block": mesh.get("block_signal"),
                    }
                )
            else:
                world = vertices @ euler_xyz_matrix(
                    mesh.get("rotation", [0, 0, 0])
                ).T + np.array(mesh.get("position", [0, 0, 0]), dtype=float)
                static.append(
                    {
                        "id": mesh["id"],
                        "tri": world[triangles],
                        "colors": colors,
                        "require": mesh.get("require_signal"),
                        "block": mesh.get("block_signal"),
                        "collapse": bool(mesh.get("collapse")),
                    }
                )
        for platform in level.get("platforms", []):
            if not _active(platform, variant):
                continue
            if platform.get("shape", "box") == "sphere":
                body = octahedron([0, 0, 0], platform.get("radius", 1.0))
                vertices, triangles = body.reshape(-1, 3), np.arange(
                    len(body) * 3
                ).reshape(-1, 3)
            else:
                vertices, triangles = (
                    BOX_VERTICES
                    * (np.array(platform.get("size", [2, 0.5, 2]), dtype=float) / 2),
                    BOX_TRIANGLES,
                )
            colors = np.tile(COLORS["platform"], (len(triangles), 1))
            matrix = euler_xyz_matrix(platform.get("rotation", [0, 0, 0]))
            if platform.get("motion"):
                self.dynamic.append(
                    {
                        "id": platform["id"],
                        "vertices": vertices,
                        "triangles": triangles,
                        "colors": colors,
                        "position": np.array(platform["position"], dtype=float),
                        "matrix": matrix,
                        "require": None,
                        "block": None,
                    }
                )
            else:
                static.append(
                    {
                        "id": platform["id"],
                        "tri": (
                            vertices @ matrix.T
                            + np.array(platform["position"], dtype=float)
                        )[triangles],
                        "colors": colors,
                        "require": None,
                        "block": None,
                        "collapse": False,
                    }
                )
        for hazard in self.hazards:
            if hazard.get("kind") in ("fire_bar", "flame_jet", "electric_rail", "lava_prominence"):
                continue
            matrix = euler_xyz_matrix(hazard.get("rotation", [0, 0, 0]))
            vertices = BOX_VERTICES * (
                np.array(hazard.get("size", [1, 1, 1]), dtype=float) / 2
            )
            static.append(
                {
                    "id": hazard["id"],
                    "tri": (
                        vertices @ matrix.T + np.array(hazard["position"], dtype=float)
                    )[BOX_TRIANGLES],
                    "colors": np.tile(COLORS["hazard"], (len(BOX_TRIANGLES), 1)),
                    "require": None,
                    "block": None,
                    "collapse": False,
                }
            )
        for pole in self.poles:
            static.append(
                {
                    "id": pole["id"],
                    "tri": prism(
                        pole["position"],
                        pole["height"],
                        min(0.16, pole.get("radius", 0.16)),
                    ),
                    "colors": np.tile(COLORS["pole"], (12, 1)),
                    "require": None,
                    "block": None,
                    "collapse": False,
                }
            )
        for water in level.get("water", []):
            if not _active(water, variant):
                continue
            body = np.asarray(water["vertices"])[
                np.asarray(water["triangles"], dtype=int)
            ]
            static.append(
                {
                    "id": water.get("id", "water"),
                    "level_signal": water.get("level_signal"),
                    "level_offset": water.get("level_offset", 0),
                    "tri": body,
                    "colors": np.tile(COLORS["water"], (len(body), 1)),
                    "require": None,
                    "block": None,
                    "collapse": False,
                }
            )
        self.static = static
        self.static_all = (
            np.concatenate([s["tri"] for s in static])
            if static
            else np.zeros((0, 3, 3))
        )
        self.static_centres = (
            self.static_all.mean(axis=1) if len(self.static_all) else np.zeros((0, 3))
        )
        self.static_slices, start = [], 0
        for s in static:
            self.static_slices.append((start, start + len(s["tri"])))
            start += len(s["tri"])

    # ------------------------------------------------------------------ per frame
    def _frame_triangles(self, state, centre):
        gone = set(state.get("collapsed_meshes") or [])
        signals = set(state.get("active_signals") or [])
        collected = set(state.get("collected") or [])
        expired = set(state.get("expired_collectibles") or [])
        spawned = (
            set(state["spawned_collectibles"])
            if "spawned_collectibles" in state
            else None
        )
        defeated = set(state.get("defeated") or [])
        poses = state.get("mesh_poses") or {}
        hidden = set(state.get("hidden_meshes") or [])
        near = (
            np.linalg.norm(self.static_centres - centre, axis=1) < self.far
            if len(self.static_centres)
            else np.zeros(0, bool)
        )
        tris, colors = [], []
        for s, (a, b) in zip(self.static, self.static_slices):
            if (
                s["id"] in gone
                or (s["require"] and s["require"] not in signals)
                or (s["block"] and s["block"] in signals)
            ):
                continue
            keep = near[a:b]
            points = s["tri"]
            if s.get("level_signal") in signals:
                shift = np.array([0, s["level_offset"], 0])
                points = points + shift
                keep = np.linalg.norm(self.static_centres[a:b] + shift - centre, axis=1) < self.far
            if keep.any():
                tris.append(points[keep])
                colors.append(s["colors"][keep])
        for body in self.dynamic:
            if (
                body["id"] in hidden
                or body["id"] in gone
                or (body["require"] and body["require"] not in signals)
                or (body["block"] and body["block"] in signals)
            ):
                continue
            pose = poses.get(body["id"])
            if pose:
                matrix, position = quaternion_matrix(pose["rotation"]), np.array(
                    pose["position"], dtype=float
                )
            else:
                matrix, position = body["matrix"], body["position"]
            scale = pose.get("scale", [1, 1, 1]) if pose else [1, 1, 1]
            world = ((body["vertices"] * scale) @ matrix.T + position)[
                body["triangles"]
            ]
            if np.linalg.norm(world.mean(axis=(0, 1)) - centre) < self.far + 25:
                tris.append(world)
                colors.append(body["colors"])
        for item in self.collectibles:
            position = state.get("collectible_positions", {}).get(
                item["id"], item["position"]
            )
            if (
                item["id"] in collected
                or item["id"] in expired
                or (spawned is not None and item["id"] not in spawned)
                or np.linalg.norm(np.array(position) - centre) > self.far
            ):
                continue
            kind = item.get("kind", "coin")
            radius = max(0.25, item.get("radius", 0.3)) * (
                1.5 if kind in ("star", "grand_star") else 1.0
            )
            body = octahedron(position, radius)
            tris.append(body)
            colors.append(
                np.tile(
                    COLORS.get(
                        "star" if kind == "grand_star" else kind, COLORS["coin"]
                    ),
                    (len(body), 1),
                )
            )
        for item in self.enemies:
            if item["id"] in defeated:
                continue
            ai = state.get("enemy_ai", {}).get(item["id"], {})
            if ai.get("projectile") is not None:
                shot = octahedron(ai["projectile"], 0.24)
                tris.append(shot)
                colors.append(np.tile(COLORS["hazard"], (len(shot), 1)))
            if ai.get("mode") == "hidden":
                continue
            position = state.get("enemy_positions", {}).get(
                item["id"], item["position"]
            )
            body = octahedron(position, item.get("radius", 0.5))
            tris.append(body)
            colors.append(np.tile(COLORS["enemy"], (len(body), 1)))
        for item in self.hearts:
            body = octahedron(item["position"], max(0.2, item.get("radius", 0.5) * 0.6))
            tris.append(body)
            colors.append(np.tile(COLORS["heart"], (len(body), 1)))
        for item in self.refills:
            body = octahedron(item["position"], max(0.2, item.get("radius", 0.5) * 0.5))
            tris.append(body)
            colors.append(np.tile(COLORS["refill"], (len(body), 1)))
        for key, position in (state.get("clone_positions") or {}).items():
            body = octahedron(position, self.clones.get(key, {}).get("radius", 0.5))
            tris.append(body)
            colors.append(np.tile(COLORS["clone"], (len(body), 1)))
        for cloud in state.get("cloud_platforms", []):
            body = (
                (BOX_VERTICES * (np.asarray(cloud["size"]) / 2))
                @ quaternion_matrix(cloud["rotation"]).T
                + cloud["position"]
            )[BOX_TRIANGLES]
            tris.append(body)
            colors.append(np.tile(COLORS["cloud"], (len(body), 1)))
        for lava in (state.get("lava_prominences") or {}).values():
            if lava["visible"]:
                body = octahedron(lava["position"], lava["radius"])
                tris.append(body)
                colors.append(np.tile(COLORS["hazard"], (len(body), 1)))
        for key, segments in (state.get("hazard_segments") or {}).items():
            if not segments:
                continue
            signature = tuple(
                tuple(s["start"]) + tuple(s["end"]) + (s["radius"],) for s in segments
            )
            cached = self._segment_cache.get(key)
            if cached is None or signature != cached[0]:
                body = np.concatenate(
                    [
                        segment_triangles(s["start"], s["end"], s["radius"])
                        for s in segments
                    ]
                )
                cached = (
                    signature,
                    body,
                    body.mean(axis=1),
                    np.tile(COLORS["hazard"], (len(body), 1)),
                )
                self._segment_cache[key] = cached
            # Most imported wires are static. Invalidate on any runtime pose or
            # radius change, and avoid shading/rasterizing distant segments.
            _, body, centres, shades = cached
            keep = np.linalg.norm(centres - centre, axis=1) < self.far
            if keep.any():
                tris.append(body[keep])
                colors.append(shades[keep])
        player = octahedron(state["position"], 0.45)
        tris.append(player)
        colors.append(np.tile(COLORS["player"], (len(player), 1)))
        return np.concatenate(tris), np.concatenate(colors)

    def _camera_scene(self, state):
        position = np.array(state["position"], dtype=float)
        facing = np.array(state.get("facing", [0, 0, 1]), dtype=float)
        up = np.array(state.get("up", [0, 1, 0]), dtype=float)
        facing = facing - up * facing.dot(up)
        facing = facing / (np.linalg.norm(facing) or 1.0)
        eye = position - facing * self.distance + up * self.height
        forward = position + up * 0.4 - eye
        if self.level.get("game_visuals") is not None and state.get("chase_camera"):
            camera = state["chase_camera"]
            eye = np.asarray(camera["eye"], dtype=float)
            forward = np.asarray(camera["target"], dtype=float) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right) or 1.0
        true_up = np.cross(right, forward)
        tris, colors = self._frame_triangles(state, position)
        relative = tris - eye
        cam = np.stack(
            [relative @ right, relative @ true_up, relative @ forward], axis=-1
        )  # (N, 3, 3): x, y, z
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        length = np.linalg.norm(normals, axis=1)
        shade = 0.45 + 0.55 * np.abs(
            (normals / np.maximum(length, 1e-9)[:, None]) @ LIGHT
        )
        return cam, colors, shade, length

    def render(self, state):
        cam, colors, shade, length = self._camera_scene(state)
        if self._gpu is not None:
            valid = length > 1e-9
            return self._gpu.render(
                cam[valid],
                colors[valid] * shade[valid, None],
                self.width,
                self.height_px,
                self.focal,
                self.far,
            )
        if self._native is not None:
            image = np.empty((self.height_px, self.width, 3), dtype=np.uint8)
            valid = length > 1e-9
            status = self._native.mrl_rasterize(
                np.ascontiguousarray(cam[valid], dtype=np.float32),
                np.ascontiguousarray(
                    colors[valid] * shade[valid, None], dtype=np.float32
                ),
                int(valid.sum()),
                self.width,
                self.height_px,
                self.focal,
                self.far,
                image,
            )
            if status:
                raise RuntimeError("Native rasterization rejected the frame")
            return image
        image = np.empty((self.height_px, self.width, 3))
        image[:] = SKY
        zbuffer = np.full((self.height_px, self.width), np.inf)
        near = 0.15
        for triangle, color, light, area in zip(cam, colors, shade, length):
            if area < 1e-9:
                continue
            visible = triangle[:, 2] > near
            if not visible.any():
                continue
            polygon = (
                self._clip_near(triangle, near) if not visible.all() else [triangle]
            )
            for part in polygon:
                self._draw(part, color * light, image, zbuffer)
        return np.clip(image * 255.0, 0, 255).astype(np.uint8)

    def render_batch(self, states, *, return_tensor=False):
        """Render states as NHWC uint8; CUDA shares bounded raster work batches.

        Scene extraction, cameras and near clipping still run on the CPU. Native
        and NumPy backends retain their single-frame implementation here; native
        environment batches have their separate ``BatchEnv.render`` interface.
        When ``return_tensor=True`` on CUDA, keeps the uint8 NHWC tensor on GPU.
        """
        states = list(states)
        if self._gpu is None:
            out = np.stack([self.render(state) for state in states]) if states else np.empty((0, self.height_px, self.width, 3), dtype=np.uint8)
            if return_tensor:
                import torch
                return torch.as_tensor(out)
            return out
        scenes, shades = [], []
        for state in states:
            cam, colors, light, length = self._camera_scene(state)
            valid = length > 1e-9
            scenes.append(cam[valid])
            shades.append(colors[valid] * light[valid, None])
        return self._gpu.render_batch(
            scenes, shades, self.width, self.height_px, self.focal, self.far, return_tensor=return_tensor
        )

    @staticmethod
    def _clip_near(triangle, near):
        inside = [v for v in triangle if v[2] > near]
        points = []
        for i in range(3):
            a, b = triangle[i], triangle[(i + 1) % 3]
            if a[2] > near:
                points.append(a)
            if (a[2] > near) != (b[2] > near):
                t = (near - a[2]) / (b[2] - a[2])
                points.append(a + (b - a) * t)
        if len(points) < 3 or not inside:
            return []
        return [
            np.array([points[0], points[i], points[i + 1]])
            for i in range(1, len(points) - 1)
        ]

    def _draw(self, tri, color, image, zbuffer):
        z = tri[:, 2]
        sx = (tri[:, 0] / z) * self.focal * (self.height_px / 2) + self.width / 2
        sy = self.height_px / 2 - (tri[:, 1] / z) * self.focal * (self.height_px / 2)
        x0, x1 = max(int(math.floor(sx.min())), 0), min(
            int(math.ceil(sx.max())), self.width - 1
        )
        y0, y1 = max(int(math.floor(sy.min())), 0), min(
            int(math.ceil(sy.max())), self.height_px - 1
        )
        if x0 > x1 or y0 > y1:
            return
        denominator = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (
            sy[0] - sy[2]
        )
        if abs(denominator) < 1e-9:
            return
        px, py = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = (
            (sy[1] - sy[2]) * (px - sx[2]) + (sx[2] - sx[1]) * (py - sy[2])
        ) / denominator
        w1 = (
            (sy[2] - sy[0]) * (px - sx[2]) + (sx[0] - sx[2]) * (py - sy[2])
        ) / denominator
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            return
        depth = 1.0 / (w0 / z[0] + w1 / z[1] + w2 / z[2])
        window = zbuffer[y0 : y1 + 1, x0 : x1 + 1]
        update = inside & (depth < window)
        if not update.any():
            return
        window[update] = depth[update]
        fog = np.clip(depth[update] / self.far, 0.0, 1.0)[:, None]
        image[y0 : y1 + 1, x0 : x1 + 1][update] = color * (1 - fog) + SKY * fog


try:
    import gymnasium as gym

    class PixelObservation(gym.Wrapper):
        """Replace the vector observation by `stack` frames, shape `(stack * channels, H, W)` of uint8.

        `grayscale=True` uses one channel per frame. With `keep_vector=True` the observation is a dict with
        `pixels` and `vector` (the original 64 floats).

        With `batch_render=True` (the default when the library has it) frames come from `BatchEnv.render`: the whole
        frame is drawn natively from the simulator state, with no JSON snapshot and no Python triangle work. It draws
        the same scene as `PixelRenderer` (see tests/test_native_batch_render.py). For many environments at once,
        call `BatchEnv.render` directly (examples/train_ppo_pixels.py).
        """

        def __init__(
            self,
            env,
            size=(64, 64),
            stack=4,
            grayscale=False,
            keep_vector=False,
            batch_render=None,
            visual_randomization=None,
            **renderer_options,
        ):
            super().__init__(env)
            native = env.unwrapped.native
            self.size = size
            self.camera = {
                "fov": renderer_options.get("fov", 75.0),
                "distance": renderer_options.get("distance", 5.0),
                "lift": renderer_options.get("height", 2.2),
                "far": renderer_options.get("far", 60.0),
            }
            available = hasattr(native._lib, "mrl_render")
            if (
                batch_render is None
            ):  # an explicit Python backend keeps the per-frame PixelRenderer
                batch_render = (
                    available and renderer_options.get("backend", "auto") == "auto"
                )
            self.batch_render = bool(batch_render)
            if self.batch_render and not available:
                raise RuntimeError("Rebuild the native library: mrl_render is missing")
            self.renderer = (
                None
                if self.batch_render
                else PixelRenderer(
                    native.level, native.variant, size=size, **renderer_options
                )
            )
            self._buffer = None
            self.stack, self.grayscale, self.keep_vector = stack, grayscale, keep_vector
            channels = 1 if grayscale else 3
            pixels = gym.spaces.Box(
                0, 255, (stack * channels, size[0], size[1]), dtype=np.uint8
            )
            self.observation_space = (
                gym.spaces.Dict({"pixels": pixels, "vector": env.observation_space})
                if keep_vector
                else pixels
            )
            self._frames = []
            self.pixel_randomizer = None
            from .observation_randomization import VisualRandomization

            self.visual_randomization = (
                VisualRandomization()
                if visual_randomization is True
                else visual_randomization
            )
            if self.visual_randomization is not None and not isinstance(
                self.visual_randomization, VisualRandomization
            ):
                raise ValueError("Use a VisualRandomization configuration or None")

        def _frame(self):
            if self.batch_render:
                self._buffer = self.env.unwrapped.native.render(
                    self.size[1],
                    self.size[0],
                    1 if self.grayscale else 3,
                    out=self._buffer,
                    **self.camera,
                )
                frame = self._buffer[0].transpose(2, 0, 1).copy()
            else:
                image = self.renderer.render(self.env.unwrapped.native.state(0))
                if self.grayscale:
                    image = (image @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)[
                        ..., None
                    ]
                frame = image.transpose(2, 0, 1)
            return (
                self.pixel_randomizer.apply(frame[None])[0]
                if self.pixel_randomizer
                else frame
            )

        def _observation(self, vector):
            pixels = np.concatenate(self._frames, axis=0)
            return {"pixels": pixels, "vector": vector} if self.keep_vector else pixels

        def reset(self, **kwargs):
            vector, info = self.env.reset(**kwargs)
            if self.visual_randomization is not None:
                from .observation_randomization import PixelRandomizer

                seed = kwargs.get("seed")
                if seed is not None or self.pixel_randomizer is None:
                    seed = (
                        seed
                        if seed is not None
                        else int(self.np_random.integers(2**63))
                    )
                    self.pixel_randomizer = PixelRandomizer(
                        1,
                        1 if self.grayscale else 3,
                        self.visual_randomization,
                        seed=seed,
                    )
                else:
                    self.pixel_randomizer.reset()
            self._frames = [self._frame()] * self.stack
            return self._observation(vector), info

        def step(self, action):
            vector, reward, terminated, truncated, info = self.env.step(action)
            self._frames = self._frames[1:] + [self._frame()]
            return self._observation(vector), reward, terminated, truncated, info

except ImportError:  # the Gymnasium wrapper is optional
    pass


class BatchPixelSource:
    """Unified batch pixel source for PPO/BTR collectors supporting native CPU and CUDA rasterization.

    ``backend="native"`` uses ``BatchEnv.render`` (Rust multi-threaded CPU rasterizer).
    ``backend="cuda"`` uses native ``mrl_scene`` export + CUDA ``GpuBatchRenderer`` (falling back
    to the legacy JSON ``PixelRenderer(backend="cuda")`` only on older libraries without ``mrl_scene``).
    ``backend="cuda-reference"`` explicitly uses the legacy JSON ``PixelRenderer(backend="cuda")``.
    Optional ``visual_randomization`` applies seeded per-episode ``PixelRandomizer`` perturbations.
    """

    def __init__(
        self,
        env,
        level,
        variant,
        size,
        channels,
        device,
        *,
        backend="native",
        visual_randomization=False,
        seed=0,
    ):
        if backend not in ("native", "cuda", "cuda-reference"):
            raise ValueError(
                f"Unsupported pixel collector backend: {backend!r} "
                "(expected 'native', 'cuda', or 'cuda-reference')"
            )
        if channels not in (1, 3):
            raise ValueError("channels must be 1 (grayscale) or 3 (RGB)")
        self.env = env
        self.size = int(size)
        self.channels = int(channels)
        self.device = device
        self.backend = backend
        self._buffer = None
        self._gpu_scene = None
        self._renderer = None
        if hasattr(env, "render_tensor"):
            pass  # a GPU batch draws its own frames
        elif backend == "cuda" and hasattr(env._lib, "mrl_scene"):
            from .gpu_scene import GpuBatchRenderer

            self._gpu_scene = GpuBatchRenderer(
                env, size=self.size, channels=self.channels, device=device
            )
        elif backend in ("cuda", "cuda-reference"):
            self._renderer = PixelRenderer(
                level, variant=variant, size=(self.size, self.size), backend="cuda"
            )
        self._luma = None
        if visual_randomization:
            from .observation_randomization import PixelRandomizer, VisualRandomization

            cfg = visual_randomization if isinstance(visual_randomization, VisualRandomization) else VisualRandomization()
            self._randomizer = PixelRandomizer(env.num_envs, self.channels, cfg, seed=seed)
        else:
            self._randomizer = None

    def reset_done(self, mask):
        if self._randomizer is not None:
            self._randomizer.reset(np.asarray(mask, dtype=bool))

    def render(self):
        """Return uint8 frames of shape ``(num_envs, channels, size, size)`` on ``self.device``."""
        import torch

        if self._gpu_scene is not None:
            planes = self._gpu_scene.render()  # (N, C, H, W) uint8 on CUDA
            if self._randomizer is not None:
                planes_np = self._randomizer.apply(planes.cpu().numpy())
                return torch.as_tensor(planes_np, dtype=torch.uint8, device=self.device)
            return planes.to(self.device, non_blocking=True)

        if self._renderer is not None:
            states = [self.env.state(i) for i in range(self.env.num_envs)]
            rgb = self._renderer.render_batch(states, return_tensor=True)  # (N, H, W, 3) uint8 on CUDA
            if self.channels == 1:
                if self._luma is None or self._luma.device != rgb.device:
                    self._luma = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=rgb.device)
                planes = (rgb.float() * self._luma).sum(dim=-1, keepdim=True).to(torch.uint8).permute(0, 3, 1, 2)
            else:
                planes = rgb.permute(0, 3, 1, 2)
            if self._randomizer is not None:
                planes_np = self._randomizer.apply(planes.cpu().numpy())
                return torch.as_tensor(planes_np, dtype=torch.uint8, device=self.device)
            return planes.to(self.device, non_blocking=True)

        if hasattr(self.env, "render_tensor"):
            frames = self.env.render_tensor(self.size, self.size, self.channels)
            # A copy: the batch overwrites its buffer on the next call.
            planes = frames.permute(0, 3, 1, 2).clone(memory_format=torch.contiguous_format)
            if self._randomizer is not None:
                planes = torch.as_tensor(self._randomizer.apply(planes.cpu().numpy()), dtype=torch.uint8)
            return planes.to(self.device, non_blocking=True)

        self._buffer = self.env.render(self.size, self.size, self.channels, out=self._buffer)
        planes_np = np.transpose(self._buffer, (0, 3, 1, 2))
        if self._randomizer is not None:
            planes_np = self._randomizer.apply(planes_np)
        return torch.as_tensor(planes_np, dtype=torch.uint8, device=self.device)

