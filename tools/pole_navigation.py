"""Optional pole transitions between real floor samples, for offline planning.

Poles are interaction proposals, never additional standing floors or collision.
The native controller must bind, climb and leave them using recorded inputs.
"""

import math
import numpy as np

from surface_navigation import SurfaceGraph


class PoleSurfaceGraph(SurfaceGraph):
    def __init__(self, triangles, safe, *, poles=(), **options):
        super().__init__(triangles, safe, **options)
        self.pole_edges = {}
        self.active_pole_hops = {}
        for pole in poles:
            self._add_pole(pole)

    def _kick_arc(self, start, end):
        # Native State::update_pole currently kicks at 12 m/s up, 10 m/s planar.
        # This envelope is a proposal; steering and a live landing are checked
        # separately in a native snapshot batch.
        delta = end - start
        determinant = 12**2 - 2 * self.gravity * delta[1]
        if determinant < 0 or delta[1] < -self.max_drop:
            return None
        duration = (12 + math.sqrt(determinant)) / self.gravity
        if (
            duration > self.max_flight_seconds
            or np.linalg.norm(delta[[0, 2]]) > 10 * duration
        ):
            return None
        times = np.linspace(0, duration, max(8, math.ceil(duration * 30)) + 1)
        path = start + times[:, None] / duration * delta
        path[:, 1] = start[1] + 12 * times - self.gravity * times**2 / 2
        return path

    def _add_pole(self, pole):
        base = np.asarray(pole["position"], dtype=float)
        top = base + [0, pole["height"] - 1, 0]
        if pole["height"] <= 1.5:
            return
        horizontal = np.linalg.norm((self.points - base)[:, [0, 2]], axis=1)
        entries = np.flatnonzero(
            (horizontal <= 3.5)
            & (self.points[:, 1] >= base[1] - self.max_rise + 0.6)
            & (self.points[:, 1] < top[1] - 0.5)
        )
        landings = np.flatnonzero(
            (horizontal <= 10 * self.max_flight_seconds)
            & (self.points[:, 1] <= top[1] + 12**2 / (2 * self.gravity))
            & (self.points[:, 1] >= top[1] - self.max_drop)
        )
        # Keep several genuinely clear alternatives per floor component. The
        # nearest sample may sit under a ledge that blocks the kick trajectory.
        exits, per_group = [], {}
        for j in landings[
            np.argsort(np.linalg.norm(self.points[landings] - top, axis=1))
        ]:
            group = int(self.component[j])
            if per_group.get(group, 0) >= 3:
                continue
            arc = self._kick_arc(top, self.points[j])
            if arc is not None and self.path_clear(arc):
                exits.append(int(j))
                per_group[group] = per_group.get(group, 0) + 1
        per_group = {}
        for i in entries[
            np.argsort(horizontal[entries] + 0.2 * (top[1] - self.points[entries, 1]))
        ]:
            group = int(self.component[i])
            if per_group.get(group, 0) >= 3:
                continue
            entry = base.copy()
            entry[1] = np.clip(self.points[i, 1] + 1, base[1] + 0.6, top[1])
            if not self.path_clear([entry, top]) or not any(
                self.path_clear(arc)
                for arc in self.arcs(self.points[i], entry, intercept=True)
            ):
                continue
            per_group[group] = per_group.get(group, 0) + 1
            for j in exits:
                destination = int(self.component[j])
                if destination == group or self.points[j, 1] < self.points[i, 1] + 1:
                    continue
                cost = float(
                    np.linalg.norm(entry - self.points[i])
                    + top[1]
                    - entry[1]
                    + np.linalg.norm(self.points[j] - top)
                    + 4
                )
                metadata = {
                    "pole": pole["id"],
                    "position": entry.tolist(),
                    "climb_to": float(top[1]),
                    "blocked_edge": [int(i), j],
                }
                self.pole_edges.setdefault((group, destination), []).append(
                    (int(i), j, cost, metadata)
                )

    def component_portals(self, source, target):
        ordinary = super().component_portals(source, target)
        existing = {(i, j) for i, j, _ in ordinary}
        result = list(ordinary)
        for i, j, cost, metadata in sorted(
            self.pole_edges.get((source, target), []), key=lambda item: item[2]
        ):
            if (i, j) in existing or (i, j) in self.blocked:
                continue
            existing.add((i, j))
            self.active_pole_hops[i, j] = metadata
            result.append((i, j, cost))
        return result

    def route(self, start, goal, **options):
        self.active_pole_hops = {}
        path = super().route(start, goal, **options)
        result = [path[0]]
        for previous, waypoint in zip(path, path[1:]):
            key = previous["node"], waypoint["node"]
            metadata = self.active_pole_hops.get(key) if waypoint["jump"] else None
            if metadata:
                result.append({"node": previous["node"], "jump": True, **metadata})
            result.append(waypoint)
        return result
