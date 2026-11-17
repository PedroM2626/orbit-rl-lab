"""Add an external human route (a list of [x, y, z] game-unit points) to a level as ordered waypoints.

The route comes from recorded play (for example the route files of the author's emulator projects).
Points are positions of the character's feet in game units; they become waypoint centers one body
radius higher, scaled to meters. The level file is never modified: a new file is written.

    python tools/import_routes.py --level levels/sweet_sweet_original.json \
        --route smg1-human-landing-v2.json --scale 0.01 --anchor-every 8 \
        --output levels/sweet_sweet_human_route.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

BODY_RADIUS = 0.45
STAR_VALUE = 10.0


class RouteError(ValueError):
    pass


def load_points(path, key):
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf8"))
    points = data.get(key) if isinstance(data, dict) else data
    if not isinstance(points, list) or len(points) < 2:
        raise RouteError(f"{path}: '{key}' must be a list of at least two points")
    clean = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point[:3]):
            raise RouteError(f"{path}: point {index} is not three finite numbers")
        clean.append([float(point[0]), float(point[1]), float(point[2])])
    return clean, hashlib.sha256(raw).hexdigest()


def build_waypoints(points, scale, radius, reward, anchor_every, variant, prefix="route"):
    waypoints = []
    last = len(points) - 1
    for index, (x, y, z) in enumerate(points):
        nx, _, nz = points[min(index + 1, last)]
        px, _, pz = points[max(index - 1, 0)] if index == last else (x, 0, z)
        dx, dz = (nx - x, nz - z) if index < last else (x - px, z - pz)
        yaw = math.atan2(dx, dz) if (dx or dz) else 0.0
        waypoints.append({
            "id": f"{prefix}_{index:03d}",
            "position": [x * scale, y * scale + BODY_RADIUS, z * scale],
            "radius": radius, "reward": reward, "yaw": yaw,
            "spawn": bool(anchor_every) and (index % anchor_every == 0),
            "respawn": False, "ordered": True,
            "variants": [variant] if variant else [],
        })
    return waypoints


def add_route(level, points, sha256, source_name, scale, radius, reward, anchor_every, variant):
    variants = [v["id"] for v in level.get("variants", [])]
    variant = variant or level.get("default_variant")
    if variant not in variants:
        raise RouteError(f"variant {variant!r} does not exist; choose one of {variants[:8]}")
    existing = {w["id"] for w in level.get("waypoints", [])}
    if any(w.startswith("route_") for w in existing):
        raise RouteError("the level already has route_* waypoints; start from the original level file")
    if reward is None:
        reward = round(min(0.1, 0.8 * STAR_VALUE / len(points)), 4)
    if reward * len(points) >= STAR_VALUE:
        raise RouteError(f"total waypoint reward {reward * len(points):.2f} must stay below the star value {STAR_VALUE}")
    new = build_waypoints(points, scale, radius, reward, anchor_every, variant)
    out = dict(level)
    out["waypoints"] = list(level.get("waypoints", [])) + new
    metadata = dict(out.get("metadata", {}))
    metadata["human_route"] = {
        "source_file": source_name, "source_sha256": sha256, "points": len(points), "scale": scale,
        "variant": variant, "reward_per_waypoint": reward, "anchor_every": anchor_every,
        "notice": "External recorded route (character feet, game units). Waypoint centers are one body radius above the points. "
                  "Moving mechanisms are not time-aligned with the recording, so a waypoint on a moving part may be unreachable.",
    }
    out["metadata"] = metadata
    return out


def add_reward_route(level, points, sha256, source_name, scale, weight, corridor, lookahead, observe, variant):
    """Attach the route as the continuous `reward.route` (to one variant, or to the whole level when variant is None)."""
    route = {
        "points": [[x * scale, y * scale + BODY_RADIUS, z * scale] for x, y, z in points],
        "weight": weight, "corridor": corridor, "lookahead": lookahead, "observe": observe,
    }
    out = dict(level)
    if variant:
        variants = [dict(v) for v in level.get("variants", [])]
        target = next((v for v in variants if v["id"] == variant), None)
        if target is None:
            raise RouteError(f"variant {variant!r} does not exist")
        target["reward"] = {**target.get("reward", {}), "route": route}
        out["variants"] = variants
    else:
        out["reward"] = {**level.get("reward", {}), "route": route}
    metadata = dict(out.get("metadata", {}))
    metadata["human_route_reward"] = {"source_file": source_name, "source_sha256": sha256, "points": len(points), "scale": scale,
                                      "variant": variant, "weight_per_meter": weight}
    out["metadata"] = metadata
    return out


def publish(path, document, force):
    path = Path(path)
    if path.exists() and not force:
        raise RouteError(f"{path} exists; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf8") as stream:
            json.dump(document, stream, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--key", default="waypoints")
    parser.add_argument("--scale", type=float, default=0.01, help="meters per game unit")
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--reward", type=float, help="per waypoint; default keeps the total under the star value")
    parser.add_argument("--anchor-every", type=int, default=0, help="mark every Nth waypoint as a start anchor (spawn: true)")
    parser.add_argument("--variant", help="variant that receives the route (default: the level's default)")
    parser.add_argument("--as", dest="kind", choices=["waypoints", "reward-route", "both"], default="waypoints",
                        help="ordered waypoints (a discrete reward per point), a continuous reward.route, or both")
    parser.add_argument("--route-weight", type=float, default=0.05, help="reward per meter for reward-route")
    parser.add_argument("--corridor", type=float, default=3.0)
    parser.add_argument("--lookahead", type=float, default=12.0)
    parser.add_argument("--observe", action="store_true", help="reward-route: show the next route point in the observation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() == args.level.resolve():
            raise RouteError("--output must differ from --level")
        level = json.loads(args.level.read_text(encoding="utf8"))
        points, digest = load_points(args.route, args.key)
        document = level
        if args.kind in ("waypoints", "both"):
            document = add_route(document, points, digest, args.route.name, args.scale, args.radius, args.reward, args.anchor_every, args.variant)
        if args.kind in ("reward-route", "both"):
            document = add_reward_route(document, points, digest, args.route.name, args.scale, args.route_weight, args.corridor,
                                        args.lookahead, args.observe, args.variant or (level.get("default_variant") if args.kind == "both" else None))
        publish(args.output, document, args.force)
    except (RouteError, OSError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{args.output}: route of {len(points)} points added as {args.kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
