"""Derive a search-only guide for mostly linear courses from collision geometry.

This is a planner heuristic, not a demonstration or an RL result. Imported level
files are never changed. Ground components and moving-platform footprints become
centres ordered along the start-to-goal axis. No connectivity proof is implied.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


def components(mesh):
    """Walkable connected components, welding coincident KCL vertices."""
    vertices = mesh["vertices"]
    offset = mesh.get("position", [0, 0, 0])
    surfaces = mesh.get("surfaces", [])
    if any(abs(x) > 1e-6 for x in mesh.get("rotation", [0, 0, 0])):
        raise ValueError("Guide generation currently requires baked mesh rotations")
    parents = {}
    points = {}

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for n, tri in enumerate(mesh["triangles"]):
        label = surfaces[n] if n < len(surfaces) else ""
        if any(s in label for s in ["DEATH", "BURNING", "DAMAGE", "NEEDLE"]):
            continue
        a, b, c = [vertices[i] for i in tri]
        ab = [b[i] - a[i] for i in range(3)]
        ac = [c[i] - a[i] for i in range(3)]
        normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ]
        if normal[1] <= 0.5 * math.sqrt(sum(x * x for x in normal)):
            continue
        keys = []
        for p in (a, b, c):
            key = tuple(round(p[i] + offset[i], 3) for i in range(3))
            parents.setdefault(key, key)
            points[key] = key
            keys.append(key)
        first = root(keys[0])
        for key in keys[1:]:
            parents[root(key)] = first
    groups = {}
    for key in points:
        groups.setdefault(root(key), []).append(key)
    return list(groups.values())


def guided_document(document, variant):
    d = deepcopy(document)
    v = next(v for v in d["variants"] if v["id"] == variant)
    start = (v.get("spawn") or d["spawn"])["position"]
    end = next(c["position"] for c in d["collectibles"] if c["id"] == v["goal_star"])
    delta = [end[i] - start[i] for i in range(3)]
    length = math.sqrt(sum(x * x for x in delta))
    if length < 1e-6:
        raise ValueError("Start and goal coincide")
    axis = [x / length for x in delta]
    targets = []
    for m in d["meshes"]:
        if m.get("variants") and variant not in m["variants"]:
            continue
        groups = components(m)
        if m.get("motion") and groups:
            groups = [sum(groups, [])]
        for group in groups:
            lo = [min(p[i] for p in group) for i in range(3)]
            hi = [max(p[i] for p in group) for i in range(3)]
            if max(b - a for a, b in zip(lo, hi)) > 100:
                continue
            centre = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
            centre[1] = hi[1] + 0.45
            along = sum((centre[i] - start[i]) * axis[i] for i in range(3))
            if 2 < along < length - 2:
                targets.append((along, centre))
    points = [list(start)]
    for _, p in sorted(targets):
        if math.dist(points[-1], p) > 2:
            points.append(p)
    points.append(list(end))
    v["reward"] = {
        "route": {
            "points": points,
            "weight": 0.3,
            "corridor": 20,
            "lookahead": 50,
            "lookbehind": 30,
        }
    }
    d.setdefault("provenance", {})["search_guide"] = {
        "kind": "geometry_centres_linear_axis",
        "variant": variant,
        "source_semantic_sha256": hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "notice": "Search-only heuristic. Not a human route, learned policy or proof of connectivity.",
    }
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    d = guided_document(json.loads(a.level.read_text(encoding="utf-8-sig")), a.variant)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(d, f)
    v = next(v for v in d["variants"] if v["id"] == a.variant)
    print(
        json.dumps(
            {
                "output": str(a.output),
                "guide_points": len(v["reward"]["route"]["points"]),
            }
        )
    )


if __name__ == "__main__":
    main()
