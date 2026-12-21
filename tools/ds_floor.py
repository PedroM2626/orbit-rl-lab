"""Where Mario can walk on the fixed floors of a DS level, to come back after a fall.

A grid over the triangles that never move. Cells join when their heights differ by a step at
most and no wall stands between them. Cells next to a drop cost more, so ways keep off edges.
"""
import heapq
import json
from pathlib import Path

import numpy as np

CELL = 0.4  # metres
STEP = 0.4  # largest height difference between neighbours
HEAD = 1.4
EDGE = 5.0  # cost of a cell beside a drop
RADIUS = 0.475  # from Mario's centre to a wall he touches


def samples(a, b, c, spacing):
    """Points of one triangle not farther apart than `spacing`."""
    n = int(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing) + 1
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = i + j <= n
    u, v = i[keep][:, None] / n, j[keep][:, None] / n
    return a + u * (b - a) + v * (c - a)


class Floor:
    def __init__(self, path):
        level = json.loads(Path(path).read_text(encoding="utf-8"))
        mesh = next(m for m in level["meshes"] if not m.get("motion") and not m.get("variants"))
        points = np.array(mesh["vertices"], float).reshape(-1, 3)
        triangles = points[np.array(mesh["triangles"]).reshape(-1, 3)]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        self.walls = triangles[np.abs(normal[:, 1]) < 0.3]
        layers, walls = {}, {}
        for (a, b, c), n in zip(triangles, normal):
            if n[1] > 0.7:
                for x, y, z in samples(a, b, c, CELL / 2):
                    heights = layers.setdefault((int(np.floor(x / CELL)), int(np.floor(z / CELL))), [])
                    if not any(abs(y - h) < STEP / 2 for h in heights):
                        heights.append(y)
            elif abs(n[1]) < 0.5:
                for x, y, z in samples(a, b, c, CELL / 2):
                    walls.setdefault((int(np.floor(x / CELL)), int(np.floor(z / CELL))), []).append(y)
        self.nodes, self.cells = [], {}
        for cell, heights in layers.items():
            standing = np.array(walls.get(cell, [np.inf]))
            for y in heights:
                if not ((standing > y + STEP) & (standing < y + HEAD)).any():
                    self.cells.setdefault(cell, []).append(len(self.nodes))
                    self.nodes.append(((cell[0] + 0.5) * CELL, y, (cell[1] + 0.5) * CELL))
        self.nodes = np.array(self.nodes)
        self.links = []
        for cell, inside in self.cells.items():
            for k in inside:
                self.links.append((k, [
                    (j, CELL * (1.4142 if dx and dz else 1.)) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz
                    for j in self.cells.get((cell[0] + dx, cell[1] + dz), ())
                    if abs(self.nodes[j][1] - self.nodes[k][1]) < STEP]))
        self.links = [found for _, found in sorted(self.links)]
        self.cost = np.array([1. if len(found) >= 8 else EDGE for found in self.links])
        self.island = np.full(len(self.nodes), -1)  # cells with the same number are joined on foot
        for first in range(len(self.nodes)):
            if self.island[first] < 0:
                self.island[first], todo = first, [first]
                while todo:
                    for other, _ in self.links[todo.pop()]:
                        if self.island[other] < 0:
                            self.island[other] = first
                            todo.append(other)

    def nearest(self, position, reach=1.2):
        """Cell of the floor under a place, or None."""
        x, y, z = position
        i, k = int(np.floor(x / CELL)), int(np.floor(z / CELL))
        best = None
        for radius in range(int(reach / CELL) + 1):
            for dx in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    for node in self.cells.get((i + dx, k + dz), ()):
                        if abs(self.nodes[node][1] - y) < 0.6:
                            away = np.hypot(self.nodes[node][0] - x, self.nodes[node][2] - z)
                            if best is None or away < best[0]:
                                best = away, node
            if best is not None:
                return best[1]
        return None

    def ways(self, goal):
        """Distance to a goal cell and the next cell toward it, for every cell that reaches it."""
        distance = np.full(len(self.nodes), np.inf)
        following = np.full(len(self.nodes), -1)
        distance[goal] = 0.
        queue = [(0., goal)]
        while queue:
            far, node = heapq.heappop(queue)
            if far > distance[node]:
                continue
            for other, length in self.links[node]:
                total = far + length * self.cost[other]
                if total < distance[other] - 1e-9:
                    distance[other], following[other] = total, node
                    heapq.heappush(queue, (total, other))
        return distance, following

    def walk(self, ways, position, count, speed=0.18):
        """Places for the next controls at walking speed, or None when no way leads there."""
        distance, following = ways
        node = self.nearest(position)
        if node is None or not np.isfinite(distance[node]):
            return None
        chain = [np.array(position, float)]
        node = following[node] if following[node] >= 0 else node
        length = 0.
        while length < count * speed + CELL:
            chain.append(self.nodes[node])
            length += np.linalg.norm(chain[-1] - chain[-2])
            if following[node] < 0:
                break
            node = following[node]
        chain = np.array(chain)
        along = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))])
        wanted = np.minimum(speed * np.arange(1, count + 1), along[-1])
        return np.stack([np.interp(wanted, along, chain[:, k]) for k in range(3)], 1)

    def below(self, position, goals, depth=8., reach=8., clear=1.5):
        """The goal and the floor to drop to first, nearest to the place, or None.

        `goals` maps a number to the result of `ways`. Floor closer than `clear` is under what he stands on.
        """
        fall = position[1] - self.nodes[:, 1]
        away = np.hypot(self.nodes[:, 0] - position[0], self.nodes[:, 2] - position[2])
        near = (fall > STEP) & (fall < depth) & (away > clear) & (away < reach) & (self.cost == 1)
        best = None
        for k, (distance, _) in goals.items():
            cells = np.flatnonzero(near & np.isfinite(distance))
            if len(cells):
                cell = cells[np.argmin(away[cells])]
                if best is None or away[cell] < best[0] - 0.5 or away[cell] < best[0] + 0.5 and k > best[1]:
                    best = away[cell], k, self.nodes[cell]
        return best and best[1:]

    def beside(self, points, reach=2.5, count=2):
        """The closest walls around each place as (nx, nz, d): Mario stays where nx*x + nz*z >= d."""
        a, b, c = self.walls[:, 0], self.walls[:, 1], self.walls[:, 2]
        normal = np.cross(b - a, c - a)
        normal = normal[:, [0, 2]] / (np.linalg.norm(normal[:, [0, 2]], axis=1, keepdims=True) + 1e-12)
        found = np.tile([0., 0., -1e9], (len(points), count, 1))
        for k, point in enumerate(np.asarray(points, float)):
            # Where the wall passes the height of his chest.
            height = point[1] + 0.6
            best = []
            near = ((self.walls[:, :, 1].min(1) <= height) & (self.walls[:, :, 1].max(1) >= height)
                    & (np.abs(((point - a)[:, [0, 2]] * normal).sum(1)) < reach))
            for i in np.flatnonzero(near):
                cut = []
                for p, q in ((a[i], b[i]), (b[i], c[i]), (c[i], a[i])):
                    if (p[1] - height) * (q[1] - height) < 0:
                        t = (height - p[1]) / (q[1] - p[1])
                        cut.append((p + t * (q - p))[[0, 2]])
                if len(cut) < 2:
                    continue
                start, along = cut[0], cut[1] - cut[0]
                t = np.clip((point[[0, 2]] - start) @ along / max(along @ along, 1e-9), 0, 1)
                away = point[[0, 2]] - start - t * along
                distance = np.linalg.norm(away)
                side = normal[i] if normal[i] @ away >= 0 else -normal[i]
                # Only a wall he faces limits him, not one whose end he passes.
                if distance < reach and side @ away > 0.8 * distance:
                    best.append((distance, *side, side @ start + RADIUS))
            kept = []
            for distance, x, z, d in sorted(best):
                if all(x * u + z * v < 0.95 for u, v, _ in kept):
                    kept.append((x, z, d))
            for j, wall in enumerate(kept[:count]):
                found[k, j] = wall
        return found
