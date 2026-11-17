"""Check an external route (points in game units) against a level's collision.

For every point, find the triangles whose horizontal projection contains it and report how far the
point is above the nearest floor. Meshes are placed at their initial pose, so points on moving parts
may legitimately miss. Needs NumPy.

    python tools/check_route.py --level levels/ttc_ds_original.json --route ttc_human_v1.json --scale 0.01
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rotation_matrix(euler):
    x, y, z = euler  # glam EulerRot::XYZ: Rx * Ry * Rz
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def world_triangles(level, moving=None):
    """Triangles at the initial pose; moving=False keeps only meshes without motion."""
    parts = []
    for mesh in level["meshes"]:
        if moving is not None and bool(mesh.get("motion")) != moving:
            continue
        vertices = np.array(mesh["vertices"], dtype=float)
        triangles = np.array(mesh["triangles"], dtype=int)
        vertices = vertices @ rotation_matrix(mesh.get("rotation", [0, 0, 0])).T + np.array(mesh.get("position", [0, 0, 0]))
        parts.append(vertices[triangles])
    return np.concatenate(parts) if parts else np.zeros((0, 3, 3))


def floor_heights(triangles, point):
    """Heights of every triangle whose XZ projection contains the point."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    x, z = point[0], point[2]
    box = ((np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0]) <= x) & (np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0]) >= x)
           & (np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]) <= z) & (np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]) >= z))
    a, b, c = a[box], b[box], c[box]
    d = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
    valid = np.abs(d) > 1e-12
    a, b, c, d = a[valid], b[valid], c[valid], d[valid]
    l1 = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / d
    l2 = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / d
    l3 = 1 - l1 - l2
    inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
    return (l1 * a[:, 1] + l2 * b[:, 1] + l3 * c[:, 1])[inside]


def check(level, points, scale, low=-0.6, high=1.2, moving=None):
    triangles = world_triangles(level, moving)
    under = on_floor = 0
    offsets = []
    for point in np.array(points, dtype=float)[:, :3] * scale:
        heights = floor_heights(triangles, point)
        if len(heights):
            under += 1
            above = point[1] - heights
            best = above[np.argmin(np.abs(above))]
            offsets.append(abs(best))
            on_floor += low <= best <= high
    return {"points": len(points), "under_a_triangle": under, "on_floor": on_floor,
            "median_abs_dy_m": float(np.median(offsets)) if offsets else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--key", default="waypoints")
    parser.add_argument("--scale", type=float, default=0.01)
    args = parser.parse_args(argv)
    level = json.loads(args.level.read_text(encoding="utf8"))
    data = json.loads(args.route.read_text(encoding="utf8"))
    points = data[args.key] if isinstance(data, dict) else data
    for label, moving in (("static meshes only", False), ("all meshes at their initial pose", None)):
        print(f"{label}: {check(level, points, args.scale, moving=moving)}")


if __name__ == "__main__":
    main()
