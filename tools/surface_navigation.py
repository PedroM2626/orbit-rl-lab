"""Geometry-only navigation heuristic for uniform-gravity platforming.

The graph is optimistic: sampled standing points and ray-clear jump arcs do
not prove controller reachability. Every suggested traversal must be replayed
through native physics. No demonstrations or policy training are involved.
"""

from collections import defaultdict
import heapq
import math

import numpy as np


def avatar_geometry(state):
    """Native collision/character state, excluding continuously ticking timers."""
    avatar = state.get("avatar", {})
    return (
        avatar.get("character"),
        avatar.get("power"),
        avatar.get("vanish_seconds", 0) != 0
        or avatar.get("power") in ("vanish", "boo"),
        avatar.get("ability_seconds", 0) > 0,
        state.get("secondary_nozzle"),
        state.get("water", 0) > 0,
    )


def rotation_xyz(angles):
    """Intrinsic XYZ, matching glam::EulerRot::XYZ (R = Rx Ry Rz)."""
    x, y, z = angles
    sx, cx, sy, cy, sz, cz = (
        math.sin(x),
        math.cos(x),
        math.sin(y),
        math.cos(y),
        math.sin(z),
        math.cos(z),
    )
    return np.array(
        [
            [cy * cz, -cy * sz, sy],
            [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy],
            [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy],
        ]
    )


def quaternion_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def sphere_geometry(radius, subdivisions=2):
    """Inscribed icosphere used only as a navigation heuristic, not physics."""
    phi = (1 + math.sqrt(5)) / 2
    vertices = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=float,
    )
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    vertices = list(vertices)
    for _ in range(subdivisions):
        cache = {}
        refined = []

        def midpoint(a, b):
            key = tuple(sorted((a, b)))
            if key not in cache:
                v = vertices[a] + vertices[b]
                v /= np.linalg.norm(v)
                cache[key] = len(vertices)
                vertices.append(v)
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = refined
    return np.asarray(vertices) * radius, np.asarray(faces)


def world_geometry(
    document, variant, state=None, *, assembly_targets=False, include_one_way=False
):
    """Current triangles; optional assembly destinations are search heuristics.

    Assembly targets propose future floors without altering native geometry or
    timers. Every proposed transition still needs an actual native rollout.
    """
    state = state or {}
    vanishing = avatar_geometry(state)[2]
    avatar = state.get("avatar", {})
    signals = set(state.get("active_signals", []))
    hidden = set(
        state.get("non_solid_meshes", state.get("hidden_meshes", []))
        + state.get("collapsed_meshes", [])
    )
    triangles = []
    safe = []
    one_way = []
    for mesh in document.get("meshes", []):
        if mesh.get("variants") and variant not in mesh["variants"]:
            continue
        future_assembly = assembly_targets and mesh.get("assembly")
        if mesh["id"] in hidden and not future_assembly:
            continue
        if mesh.get("require_signal") and mesh["require_signal"] not in signals:
            continue
        if mesh.get("block_signal") and mesh["block_signal"] in signals:
            continue
        pose = None if future_assembly else state.get("mesh_poses", {}).get(mesh["id"])
        matrix = (
            quaternion_matrix(pose["rotation"])
            if pose
            else rotation_xyz(mesh.get("rotation", [0, 0, 0]))
        )
        position = pose["position"] if pose else mesh.get("position", [0, 0, 0])
        scale = pose.get("scale", [1, 1, 1]) if pose else [1, 1, 1]
        vertices = (np.asarray(mesh["vertices"]) * scale) @ matrix.T + position
        labels = mesh.get("surfaces", [])
        for i, t in enumerate(mesh["triangles"]):
            label = labels[i] if i < len(labels) else ""
            tokens = set(label.split("@", 1)[0].split("_"))
            if (
                vanishing
                and tokens.intersection(("VANISH", "PHASE"))
                or "DRILLABLE" in tokens
                and avatar.get("power") == "drill"
                and avatar.get("ability_seconds", 0) > 0
                or "BULB" in tokens
                and avatar.get("power") != "bulb"
            ):
                continue
            triangles.append(vertices[t])
            one_way.append(bool(mesh.get("motion", {}).get("ride_cloud")))
            safe.append(
                not any(
                    k in label
                    for k in ("DEATH", "BURNING", "DAMAGE", "NEEDLE", "QUICKSAND")
                )
            )
    # Authored box platforms let the same planner exercise synthetic regressions.
    corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    faces = [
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
    for p in document.get("platforms", []):
        if p.get("variants") and variant not in p["variants"]:
            continue
        if p.get("shape", "box") not in ("box", "sphere"):
            raise ValueError("Unknown navigation platform shape")
        pose = state.get("mesh_poses", {}).get(p["id"])
        matrix = (
            quaternion_matrix(pose["rotation"])
            if pose
            else rotation_xyz(p.get("rotation", [0, 0, 0]))
        )
        position = pose["position"] if pose else p["position"]
        if p.get("shape") == "sphere":
            local, indices = sphere_geometry(p.get("radius", 0.5))
        else:
            local, indices = corners * np.asarray(p["size"]), np.asarray(faces)
        vertices = local @ matrix.T + position
        triangles.extend(vertices[indices])
        safe.extend([True] * len(indices))
        one_way.extend([False] * len(indices))
    if not triangles:
        raise ValueError("No collision triangles to navigate")
    result = np.asarray(triangles, dtype=np.float64), np.asarray(safe, dtype=bool)
    return (*result, np.asarray(one_way, dtype=bool)) if include_one_way else result


class TriangleQuery:
    """Reusable body-clearance and swept-ray queries, independent of gravity."""

    def __init__(self, triangles, radius=0.45, one_way=None):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        if (
            self.triangles.ndim != 3
            or self.triangles.shape[1:] != (3, 3)
            or not len(self.triangles)
            or not np.isfinite(self.triangles).all()
        ):
            raise ValueError("Collision triangles must have finite shape (N,3,3)")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Body radius must be positive and finite")
        self.radius = radius
        self.one_way = (
            np.zeros(len(self.triangles), dtype=bool)
            if one_way is None
            else np.asarray(one_way, dtype=bool)
        )
        if self.one_way.shape != (len(self.triangles),):
            raise ValueError("One-way flags must match collision triangles")
        self.lo = self.triangles.min(axis=1)
        self.hi = self.triangles.max(axis=1)
        self.edge1 = self.triangles[:, 1] - self.triangles[:, 0]
        self.edge2 = self.triangles[:, 2] - self.triangles[:, 0]

    def clearance(self, p, radius):
        p = np.asarray(p)
        chosen = np.flatnonzero(
            ((self.lo <= p + radius) & (self.hi >= p - radius)).all(axis=1)
        )
        if not len(chosen):
            return True
        t = self.triangles[chosen]
        ab = t[:, 1] - t[:, 0]
        ac = t[:, 2] - t[:, 0]
        ap = p - t[:, 0]
        aa = (ab * ab).sum(axis=1)
        bb = (ac * ac).sum(axis=1)
        cross = (ab * ac).sum(axis=1)
        den = aa * bb - cross * cross
        u = (bb * (ap * ab).sum(axis=1) - cross * (ap * ac).sum(axis=1)) / np.maximum(
            den, 1e-20
        )
        v = (aa * (ap * ac).sum(axis=1) - cross * (ap * ab).sum(axis=1)) / np.maximum(
            den, 1e-20
        )
        projection = t[:, 0] + u[:, None] * ab + v[:, None] * ac
        d = np.where(
            (u >= 0) & (v >= 0) & (u + v <= 1),
            ((p - projection) ** 2).sum(axis=1),
            np.inf,
        )
        for k, l in ((0, 1), (1, 2), (2, 0)):
            edge = t[:, l] - t[:, k]
            along = np.clip(
                ((p - t[:, k]) * edge).sum(axis=1)
                / np.maximum((edge * edge).sum(axis=1), 1e-20),
                0,
                1,
            )
            d = np.minimum(d, ((p - t[:, k] - along[:, None] * edge) ** 2).sum(axis=1))
        return not (d < radius * radius).any()

    def path_clear(self, path):
        path = np.asarray(path)
        if len(path) < 2:
            return self._path_clear_chunk(path)
        # Test short stretches first. A whole-arc bounding box can cover most
        # of a dense course; broadcasting every ray against all those triangles
        # was both expensive and prevented early rejection at the first wall.
        return all(
            self._path_clear_chunk(path[start : start + 9])
            for start in range(0, len(path) - 1, 8)
        )

    def _path_clear_chunk(self, path):
        offsets = np.array(
            [
                [0, 0, 0],
                [0, self.radius * 0.8, 0],
                [0, -self.radius * 0.8, 0],
                [self.radius * 0.8, 0, 0],
                [-self.radius * 0.8, 0, 0],
                [0, 0, self.radius * 0.8],
                [0, 0, -self.radius * 0.8],
            ]
        )
        origins = (path[:-1, None, :] + offsets).reshape(-1, 3)
        deltas = np.repeat(path[1:] - path[:-1], len(offsets), axis=0)
        mask = (
            (self.lo <= path.max(axis=0) + self.radius)
            & (self.hi >= path.min(axis=0) - self.radius)
        ).all(axis=1)
        if not mask.any():
            return True
        a = self.triangles[mask, 0]
        e1 = self.edge1[mask]
        e2 = self.edge2[mask]
        h = np.cross(deltas[:, None, :], e2)
        determinant = (e1 * h).sum(axis=2)
        inv = np.divide(
            1.0,
            determinant,
            out=np.zeros_like(determinant),
            where=abs(determinant) > 1e-9,
        )
        start = origins[:, None, :] - a
        u = inv * (start * h).sum(axis=2)
        q = np.cross(start, e1)
        v = inv * (deltas[:, None, :] * q).sum(axis=2)
        at = inv * (e2 * q).sum(axis=2)
        return not (
            (abs(determinant) > 1e-9)
            & (u >= 0)
            & (v >= 0)
            & (u + v <= 1)
            & (at > 1e-4)
            & (at < 1 - 1e-4)
            & ~(self.one_way[mask][None, :] & (deltas[:, 1, None] > 0))
        ).any()


class SurfaceGraph(TriangleQuery):
    def __init__(
        self,
        triangles,
        safe,
        *,
        cell=0.5,
        gravity=25.0,
        jump_speed=16.0,
        radius=0.45,
        jump_modes=None,
        max_drop=10,
        sample_bounds=None,
        max_flight_seconds=6,
        portal_candidates=96,
        one_way=None,
    ):
        if not all(
            math.isfinite(x) and x > 0
            for x in (cell, gravity, jump_speed, radius, max_drop, max_flight_seconds)
        ):
            raise ValueError("Navigation scales must be positive")
        super().__init__(triangles, radius, one_way)
        self.cell = cell
        self.max_drop = max_drop
        self.max_flight_seconds = max_flight_seconds
        if type(portal_candidates) is not int or portal_candidates < 1:
            raise ValueError("Portal candidate budget must be a positive integer")
        self.portal_candidates = portal_candidates
        self.sample_bounds = (
            None if sample_bounds is None else np.asarray(sample_bounds, dtype=float)
        )
        if self.sample_bounds is not None and (
            self.sample_bounds.shape != (2, 3)
            or not np.isfinite(self.sample_bounds).all()
            or not (self.sample_bounds[0] < self.sample_bounds[1]).all()
        ):
            raise ValueError("Sampling bounds must be finite ordered xyz corners")
        self.gravity = gravity
        self.jump_speed = jump_speed
        # (vertical launch speed, downward acceleration, maximum planar speed).
        # Multiple modes matter: a high triple jump may hit a ceiling that a
        # low, reduced-gravity long jump can pass under.
        self.jump_modes = list(jump_modes or [(jump_speed, gravity, 10.5)])
        if not self.jump_modes or any(
            len(mode) != 3 or not all(math.isfinite(x) and x > 0 for x in mode)
            for mode in self.jump_modes
        ):
            raise ValueError("Jump modes must contain three positive finite values")
        self.max_rise = max(v * v / (2 * g) for v, g, _ in self.jump_modes) - 0.15
        self.max_range = max(2 * v / g * speed for v, g, speed in self.jump_modes)
        self.radius = radius
        normal = np.cross(self.edge1, self.edge2)
        length = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(length[:, None], 1e-12)
        samples = {}
        for tri, n in zip(
            self.triangles[np.asarray(safe) & (normal[:, 1] > 0.56)],
            normal[np.asarray(safe) & (normal[:, 1] > 0.56)],
        ):
            a, b, c = tri
            first = np.ceil(tri[:, [0, 2]].min(axis=0) / cell).astype(int)
            last = np.floor(tri[:, [0, 2]].max(axis=0) / cell).astype(int)
            if self.sample_bounds is not None:
                first = np.maximum(
                    first, np.ceil(self.sample_bounds[0, [0, 2]] / cell).astype(int)
                )
                last = np.minimum(
                    last, np.floor(self.sample_bounds[1, [0, 2]] / cell).astype(int)
                )
                if (first > last).any():
                    continue
            if np.prod(last - first + 1) > 2_000_000:
                raise ValueError("Triangle sampling budget exceeded")
            denom = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
            for ix in range(first[0], last[0] + 1):
                for iz in range(first[1], last[1] + 1):
                    x, z = ix * cell, iz * cell
                    u = (
                        (b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])
                    ) / denom
                    v = (
                        (c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])
                    ) / denom
                    if min(u, v, 1 - u - v) < -1e-6:
                        continue
                    y = (
                        u * a[1]
                        + v * b[1]
                        + (1 - u - v) * c[1]
                        + (radius + 0.025) / n[1]
                    )
                    if (
                        self.sample_bounds is not None
                        and not self.sample_bounds[0, 1]
                        <= y
                        <= self.sample_bounds[1, 1]
                    ):
                        continue
                    samples[(ix, iz, round(y / 0.15))] = [x, y, z]
        values = [p for p in samples.values() if self.clearance(p, radius - 0.025)]
        if not values:
            raise ValueError("No body-clear standing samples")
        self.points = np.asarray(values)
        self.columns = defaultdict(list)
        self.buckets = defaultdict(list)
        for i, p in enumerate(self.points):
            self.columns[self.column(p)].append(i)
            self.buckets[(math.floor(p[0] / 3), math.floor(p[2] / 3))].append(i)
        self.walk_cache = {}
        self.walks = [[] for _ in self.points]
        self.arc_cache = {}
        self.blocked = set()
        self.boundary = []
        parents = list(range(len(self.points)))

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for i, p in enumerate(self.points):
            x, z = self.column(p)
            self.boundary.append(
                any(
                    not any(
                        abs(self.points[j, 1] - p[1]) < cell * 0.8
                        for j in self.columns.get((x + dx, z + dz), [])
                    )
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                )
            )

            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in self.columns.get((x + dx, z + dz), []):
                        if j < i and abs(self.points[j, 1] - p[1]) < cell * 1.1:
                            key = (j, i)
                            clear = self.path_clear([self.points[j], p])
                            self.walk_cache[key] = clear
                            if clear:
                                parents[root(j)] = root(i)
                                distance = float(np.linalg.norm(self.points[j] - p))
                                self.walks[i].append((j, distance))
                                self.walks[j].append((i, distance))
        self.component = np.array([root(i) for i in range(len(self.points))])
        self.boundary = np.asarray(self.boundary)
        self.groups = {
            key: np.flatnonzero(self.component == key)
            for key in np.unique(self.component)
        }
        self.portals = {}
        self.group_bounds = {
            key: (self.points[ids].min(axis=0), self.points[ids].max(axis=0))
            for key, ids in self.groups.items()
        }

    def column(self, p):
        return (round(p[0] / self.cell), round(p[2] / self.cell))

    def arcs(self, a, b, *, intercept=False):
        delta = b - a
        horizontal = np.linalg.norm(delta[[0, 2]])
        if delta[1] < -self.max_drop or delta[1] > self.max_rise:
            return
        modes = self.jump_modes
        if delta[1] < -1:
            modes = [(0.0, self.gravity, 10.5)] + modes
        for vy, gravity, max_speed in modes:
            discriminant = vy * vy - 2 * gravity * delta[1]
            if discriminant < 0:
                continue
            times = [(vy + math.sqrt(discriminant)) / gravity]
            if intercept:
                times.insert(0, (vy - math.sqrt(discriminant)) / gravity)
            for t in times:
                if (
                    t < 0.05
                    or t > self.max_flight_seconds
                    or horizontal / t > max_speed
                ):
                    continue
                time = np.linspace(0, t, max(5, math.ceil(t * 20)))
                path = a + (time / t)[:, None] * delta
                path[:, 1] = a[1] + vy * time - 0.5 * gravity * time * time
                yield path

    def arc(self, a, b):
        return next(self.arcs(np.asarray(a), np.asarray(b)), None)

    def nearest(self, p):
        return int(np.argmin(np.linalg.norm(self.points - np.asarray(p), axis=1)))

    def walk_route(self, source, target):
        queue = [(0.0, source)]
        cost = {source: 0.0}
        parent = {source: None}
        while queue:
            _, i = heapq.heappop(queue)
            if i == target:
                path = []
                while i is not None:
                    path.append(i)
                    i = parent[i]
                return list(reversed(path))
            for j, weight in self.walks[i]:
                if (i, j) in self.blocked:
                    continue
                new = cost[i] + weight
                if new < cost.get(j, math.inf):
                    cost[j] = new
                    parent[j] = i
                    heapq.heappush(
                        queue,
                        (
                            new
                            + float(
                                np.linalg.norm(self.points[j] - self.points[target])
                            ),
                            j,
                        ),
                    )
        raise ValueError("A blocked walking edge disconnected the sampled platform")

    def component_portals(self, source, target):
        key = (source, target)
        if key not in self.portals:
            self.portals[key] = []
            lo, hi = self.group_bounds[source]
            other_lo, other_hi = self.group_bounds[target]
            gap = np.maximum(0, np.maximum(other_lo - hi, lo - other_hi))
            if (
                np.linalg.norm(gap[[0, 2]]) > self.max_range + 10
                or other_lo[1] - hi[1] > self.max_rise
                or other_hi[1] - lo[1] < -self.max_drop
            ):
                return []
            a = self.groups[source]
            b = self.groups[target]
            a = a[self.boundary[a]]
            b = b[self.boundary[b]]
            if not len(a) or not len(b):
                return []
            if len(a) > 256:
                a = a[np.linspace(0, len(a) - 1, 256, dtype=int)]
            if len(b) > 256:
                b = b[np.linspace(0, len(b) - 1, 256, dtype=int)]
            delta = self.points[b][None, :, :] - self.points[a][:, None, :]
            distance = np.linalg.norm(delta, axis=2)
            allowed = (
                ((delta[:, :, [0, 2]] ** 2).sum(axis=2) <= (self.max_range + 10) ** 2)
                & (delta[:, :, 1] <= self.max_rise)
                & (delta[:, :, 1] >= -self.max_drop)
            )
            pairs = np.flatnonzero(allowed)
            if not len(pairs):
                return []
            order = pairs[np.argsort(distance.reshape(-1)[pairs])]
            near = max(1, self.portal_candidates // 3)
            distributed = self.portal_candidates - near
            chosen = list(order[:near])
            if distributed:
                chosen += list(
                    order[
                        np.linspace(
                            0, len(order) - 1, min(distributed, len(order)), dtype=int
                        )
                    ]
                )
            for flat in dict.fromkeys(chosen):
                ai, bi = divmod(int(flat), len(b))
                i, j = int(a[ai]), int(b[bi])
                if any(
                    np.linalg.norm(self.points[i] - self.points[x]) < 1
                    and np.linalg.norm(self.points[j] - self.points[y]) < 1
                    for x, y, _ in self.portals[key]
                ):
                    continue
                if any(
                    self.path_clear(arc)
                    for arc in self.arcs(self.points[i], self.points[j])
                ):
                    cost = (
                        float(distance[ai, bi]) + 2 + max(0.0, float(delta[ai, bi, 1]))
                    )
                    self.portals[key].append((i, j, cost))
                    if len(self.portals[key]) >= 6:
                        break
        return [p for p in self.portals[key] if (p[0], p[1]) not in self.blocked]

    def route(self, start, goal, *, max_expansions=20000):
        first, last = self.nearest(start), self.nearest(goal)
        source, target = int(self.component[first]), int(self.component[last])
        queue = [(0.0, source)]
        cost = {source: 0.0}
        parent = {source: None}
        closed = set()
        while queue and len(closed) < max_expansions:
            _, group = heapq.heappop(queue)
            if group in closed:
                continue
            if group == target:
                edges = []
                while parent[group] is not None:
                    previous, i, j = parent[group]
                    edges.append((i, j))
                    group = previous
                path = [
                    {
                        "node": first,
                        "position": self.points[first].tolist(),
                        "jump": False,
                    }
                ]
                current = first
                for i, j in reversed(edges):
                    path.extend(
                        {"node": k, "position": self.points[k].tolist(), "jump": False}
                        for k in self.walk_route(current, i)[1:]
                    )
                    path.append(
                        {"node": j, "position": self.points[j].tolist(), "jump": True}
                    )
                    current = j
                path.extend(
                    {"node": k, "position": self.points[k].tolist(), "jump": False}
                    for k in self.walk_route(current, last)[1:]
                )
                return path
            closed.add(group)
            for next_group in self.groups:
                if next_group == group or next_group in closed:
                    continue
                for i, j, weight in self.component_portals(group, next_group):
                    new = cost[group] + weight
                    if new < cost.get(next_group, math.inf):
                        cost[next_group] = new
                        parent[next_group] = (group, i, j)
                        lo, hi = self.group_bounds[next_group]
                        gap = np.maximum(
                            0,
                            np.maximum(lo - self.points[last], self.points[last] - hi),
                        )
                        heapq.heappush(
                            queue, (new + float(np.linalg.norm(gap)), next_group)
                        )
        self.last_closed = closed
        raise ValueError(
            f"No geometric route after {len(closed)} platform expansions ({len(self.points)} standing samples, {len(self.groups)} platforms)"
        )
