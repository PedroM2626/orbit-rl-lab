"""Optimistic navigation sampled in the simulator's current local gravity.

This proposes geometry paths; only native execution can establish reachability.
It is not a policy, a physics replacement, or training data for an RL learner.
"""

from collections import defaultdict
import math
import time
import numpy as np

from surface_navigation import SurfaceGraph, TriangleQuery


def tangent_frames(up):
    """Same X-projection / Z-fallback basis as native stick controls."""
    up = np.asarray(up, dtype=np.float64)
    reference = np.tile([1.0, 0.0, 0.0], (len(up), 1))
    reference[np.abs(up[:, 0]) >= 0.95] = [0.0, 0.0, 1.0]
    right = reference - up * np.sum(reference * up, axis=1)[:, None]
    right /= np.maximum(np.linalg.norm(right, axis=1)[:, None], 1e-12)
    return right, np.cross(right, up)


class GravitySurfaceGraph(SurfaceGraph):
    """SurfaceGraph's component routing with 3D sampling and local jump frames.

    ``sample_gravity`` is normally NativeKinematics.gravity at the current state.
    Mechanism/signal changes require rebuilding the graph. Ballistic portals use
    launch-point gravity as a heuristic; native rollouts reject invalid edges.
    """

    def __init__(
        self,
        triangles,
        safe,
        sample_gravity,
        *,
        cell=1.0,
        radius=0.45,
        jump_modes=None,
        sample_budget=150_000,
        bounds=None,
    ):
        if not math.isfinite(cell) or cell <= 0 or sample_budget < 1:
            raise ValueError("Invalid gravity navigation sampling budget/scale")
        TriangleQuery.__init__(self, triangles, radius)
        started = time.perf_counter()
        safe = np.asarray(safe, dtype=bool)
        if safe.shape != (len(self.triangles),):
            raise ValueError("Safe mask must match triangle count")
        self.sample_gravity = sample_gravity
        self.cell = cell
        self.max_drop = 10
        self.max_flight_seconds = 6
        self.portal_candidates = 96
        self.bounds = None if bounds is None else np.asarray(bounds, dtype=float)
        if self.bounds is not None and (
            self.bounds.shape != (2, 3)
            or not np.isfinite(self.bounds).all()
            or not (self.bounds[0] < self.bounds[1]).all()
        ):
            raise ValueError(
                "Navigation bounds must be finite minimum/maximum 3D points"
            )
        self.gravity = 28.0
        self.jump_modes = list(
            jump_modes
            or [
                (11.5, 28.0, 10.0),
                (13.0, 28.0, 10.0),
                (16.0, 28.0, 10.0),
                (8.0, 28.0, 17.0),
            ]
        )
        if not self.jump_modes or any(
            len(m) != 3 or not all(math.isfinite(x) and x > 0 for x in m)
            for m in self.jump_modes
        ):
            raise ValueError("Jump modes must contain three positive finite values")
        self.max_rise = max(v * v / (2 * g) for v, g, _ in self.jump_modes)
        self.max_range = max(2 * v / g * s for v, g, s in self.jump_modes)
        normals = np.cross(self.edge1, self.edge2)
        lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(lengths[:, None], 1e-12)
        samples, sample_normals = [], []
        for tri, n, allowed, area in zip(self.triangles, normals, safe, lengths):
            if not allowed or area < 1e-9:
                continue
            # Project on the dominant coordinate plane; no world-Y assumption.
            dropped = int(np.argmax(np.abs(n)))
            axes = [i for i in range(3) if i != dropped]
            a, b, c = tri[:, axes]
            first = np.ceil(tri[:, axes].min(axis=0) / cell).astype(int)
            last = np.floor(tri[:, axes].max(axis=0) / cell).astype(int)
            if self.bounds is not None:
                first = np.maximum(
                    first, np.ceil(self.bounds[0, axes] / cell).astype(int)
                )
                last = np.minimum(
                    last, np.floor(self.bounds[1, axes] / cell).astype(int)
                )
            count = int(np.prod(np.maximum(0, last - first + 1)))
            if count > sample_budget:
                raise ValueError("Triangle sampling budget exceeded")
            grid = np.array(
                [
                    (x * cell, y * cell)
                    for x in range(first[0], last[0] + 1)
                    for y in range(first[1], last[1] + 1)
                ],
                dtype=float,
            ).reshape(-1, 2)
            # Small triangles still supply their centroid; shared-grid samples
            # on larger faces keep adjacent source meshes connected.
            grid = np.vstack([grid, (a + b + c) / 3])
            denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            u = (
                (b[1] - c[1]) * (grid[:, 0] - c[0])
                + (c[0] - b[0]) * (grid[:, 1] - c[1])
            ) / denominator
            v = (
                (c[1] - a[1]) * (grid[:, 0] - c[0])
                + (a[0] - c[0]) * (grid[:, 1] - c[1])
            ) / denominator
            keep = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
            foot = (
                u[keep, None] * tri[0]
                + v[keep, None] * tri[1]
                + (1 - u[keep] - v[keep])[:, None] * tri[2]
            )
            if self.bounds is not None:
                foot = foot[
                    ((foot >= self.bounds[0]) & (foot <= self.bounds[1])).all(axis=1)
                ]
            samples.extend(foot + n * (radius + 0.025))
            sample_normals.extend([n] * len(foot))
            if len(samples) > sample_budget:
                raise ValueError("Surface sampling budget exceeded")
        if not samples:
            raise ValueError("No surface samples")
        samples = np.asarray(samples)
        gravity = self._gravity(samples)
        strength = np.linalg.norm(gravity, axis=1)
        ups = -gravity / np.maximum(strength[:, None], 1e-12)
        keep = (strength > 1e-6) & (
            np.sum(np.asarray(sample_normals) * ups, axis=1) > 0.56
        )
        deduplicated = {}
        for p, up in zip(samples[keep], ups[keep]):
            key = tuple(np.rint(p / (cell * 0.2)).astype(int))
            if key not in deduplicated and self.clearance(p, radius - 0.025):
                deduplicated[key] = (p, up)
        if not deduplicated:
            raise ValueError("No body-clear standing samples in current gravity")
        self.points = np.array([v[0] for v in deduplicated.values()])
        self.ups = np.array([v[1] for v in deduplicated.values()])
        self.blocked = set()
        self.walks = [[] for _ in self.points]
        self.walk_cache = {}
        self.arc_cache = {}
        self.portals = {}
        parents = list(range(len(self.points)))

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        buckets = defaultdict(list)
        reach = cell * 2.05
        for i, (p, up) in enumerate(zip(self.points, self.ups)):
            key = tuple(np.floor(p / reach).astype(int))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in buckets.get(
                            (key[0] + dx, key[1] + dy, key[2] + dz), ()
                        ):
                            delta = p - self.points[j]
                            distance = np.linalg.norm(delta)
                            if distance > reach or self.ups[j].dot(up) < 0.3:
                                continue
                            if (
                                abs(delta.dot(up)) > cell * 0.9
                                or abs(delta.dot(self.ups[j])) > cell * 0.9
                            ):
                                continue
                            if self.path_clear([self.points[j], p]):
                                parents[root(j)] = root(i)
                                self.walks[i].append((j, float(distance)))
                                self.walks[j].append((i, float(distance)))
            buckets[key].append(i)
        self.component = np.array([root(i) for i in range(len(self.points))])
        self.groups = {
            key: np.flatnonzero(self.component == key)
            for key in np.unique(self.component)
        }
        self.group_bounds = {
            key: (self.points[ids].min(axis=0), self.points[ids].max(axis=0))
            for key, ids in self.groups.items()
        }
        self.boundary = np.ones(len(self.points), bool)
        self.stats = {
            "triangles": len(self.triangles),
            "raw_samples": len(samples),
            "gravity_floor_samples": int(keep.sum()),
            "standing_samples": len(self.points),
            "components": len(self.groups),
            "walk_edges": sum(map(len, self.walks)) // 2,
            "non_world_y_samples": int((self.ups[:, 1] < 0.99).sum()),
            "build_seconds": time.perf_counter() - started,
        }

    def _gravity(self, positions):
        values = np.asarray(
            self.sample_gravity(np.asarray(positions, np.float32)), dtype=np.float64
        )
        if values.shape != np.asarray(positions).shape or not np.isfinite(values).all():
            raise ValueError(
                "Gravity sampler must return finite vectors for every position"
            )
        return values

    def arcs(self, a, b, *, intercept=False):
        a, b = np.asarray(a), np.asarray(b)
        acceleration = self._gravity(a[None, :])[0]
        magnitude = np.linalg.norm(acceleration)
        if magnitude < 1e-6:
            return
        up = -acceleration / magnitude
        delta = b - a
        height = delta.dot(up)
        planar = delta - up * height
        distance = np.linalg.norm(planar)
        for vy, reference_g, speed in self.jump_modes:
            g = magnitude * reference_g / self.gravity
            discriminant = vy * vy - 2 * g * height
            if discriminant < 0 or height < -10:
                continue
            times = [(vy + math.sqrt(discriminant)) / g]
            if intercept:
                times.insert(0, (vy - math.sqrt(discriminant)) / g)
            for duration in times:
                if duration < 0.05 or distance / duration > speed:
                    continue
                t = np.linspace(0, duration, max(5, math.ceil(duration * 20)))
                yield a + planar * (t[:, None] / duration) + up * (
                    vy * t - 0.5 * g * t * t
                )[:, None]

    def component_portals(self, source, target):
        key = (source, target)
        if key not in self.portals:
            self.portals[key] = []
            lo, hi = self.group_bounds[source]
            other_lo, other_hi = self.group_bounds[target]
            gap = np.maximum(0, np.maximum(other_lo - hi, lo - other_hi))
            if np.linalg.norm(gap) > self.max_range + 12:
                return []
            a, b = self.groups[source], self.groups[target]
            a = a[np.linspace(0, len(a) - 1, min(96, len(a)), dtype=int)]
            b = b[np.linspace(0, len(b) - 1, min(96, len(b)), dtype=int)]
            distances = np.linalg.norm(
                self.points[a][:, None, :] - self.points[b][None, :, :], axis=2
            )
            for flat in np.argsort(distances, axis=None)[:128]:
                ai, bi = divmod(int(flat), len(b))
                i, j = int(a[ai]), int(b[bi])
                if distances[ai, bi] > self.max_range + 12:
                    break
                if any(
                    np.linalg.norm(self.points[i] - self.points[x]) < self.cell
                    and np.linalg.norm(self.points[j] - self.points[y]) < self.cell
                    for x, y, _ in self.portals[key]
                ):
                    continue
                if any(
                    self.path_clear(arc)
                    for arc in self.arcs(self.points[i], self.points[j])
                ):
                    self.portals[key].append((i, j, float(distances[ai, bi]) + 2))
                    if len(self.portals[key]) >= 6:
                        break
        return [p for p in self.portals[key] if (p[0], p[1]) not in self.blocked]
