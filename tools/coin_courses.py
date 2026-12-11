"""Procedural purple-coin courses, variations of existing ones, and their floor maps.

Courses are built in the "action frame" of Luigi's Purple Coin Chaos, ``(x, up, w)``, where a
stick of ``(1, 0)`` moves along ``+x``, ``(0, 1)`` along ``+w`` and ``up`` is away from the
ground. The chaos stage's gravity points along world ``+y``, so ``world = (x, -up, -w)`` and a
policy trained here reads that stage without conversion.

A generated course is a chain of modules (field, gaps, stairs, islands, bridge) whose gaps,
steps, tile sizes, collapse share and replay clones grow with ``difficulty`` in [0, 1]. The
``full`` courses add moving platforms (ferry, slider, lift, spinner) and put the star, which
appears once the coins it asks for are taken, on a fixed pad at the far end.
``vary`` and ``jitter_physics`` change an existing level: coin subset, start tile, collapse
and clone timing, gravity and speeds.

    python tools/coin_courses.py --seed 7 --difficulty 0.5 --output runs/course.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from chaos_level_view import rotation
from galaxy_responses import COURSE_RESPONSES

GRAVITY = 28.0
TILE = 4.0                 # the chaos stage's tile
COLLAPSE_SECONDS = 140 / 60
PICKUP_HEIGHT = 0.3        # coin centre above the floor
CELL = 0.5                 # floor map resolution in meters
LETHAL = ("SURFACE_SINK_DEATH_MUD", "SURFACE_BURNING")
FLIP = np.array([1.0, -1.0, -1.0])
MODULES = ("field", "gaps", "stairs", "islands", "bridge")
MOVERS = ("ferry", "slider", "lift", "spinner")
DOCK = 3.0                 # fixed tile before and after a moving platform


def _world(x, up, w):
    return [round(float(x), 3), round(float(-up), 3), round(float(-w), 3)]


def _module(kind, rng, d):
    """Tiles of one module as (along, across, up, size_along, size_across), starting at
    along = 0; returns them with the module's exit (along, across, up)."""
    gap = lambda: d * rng.uniform(0.8, 3.2)
    size = TILE - 1.8 * d * rng.random()
    tiles = []
    if kind == "field":
        columns, rows = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        middle = rows // 2
        for i in range(columns):
            for j in range(rows):
                # Holes never cut the middle row, which is the way through.
                if j != middle and rng.random() < 0.35 * d:
                    continue
                tiles.append((TILE / 2 + i * TILE, (j - middle) * TILE, 0.0, TILE, TILE))
        return tiles, (columns * TILE, 0.0, 0.0)
    if kind == "gaps":
        along = 0.0
        for _ in range(int(rng.integers(3, 6))):
            length = size
            tiles.append((along + length / 2, 0.0, 0.0, length, size))
            along += length + gap()
        return tiles, (along, 0.0, 0.0)
    if kind == "stairs":
        along, up = 0.0, 0.0
        rise = (1 if rng.random() < 0.5 else -1) * d * rng.uniform(0.4, 1.6)
        for _ in range(int(rng.integers(3, 6))):
            tiles.append((along + size / 2, 0.0, up, size, size))
            along += size + 0.4 * gap()
            up += rise
        return tiles, (along, 0.0, up - rise)
    if kind == "islands":
        along, across = 0.0, 0.0
        for _ in range(int(rng.integers(4, 7))):
            tiles.append((along + size / 2, across, 0.0, size, size))
            along += size + 0.6 * gap()
            across += (0.8 * size + 0.5 * gap()) * rng.choice((-1.0, 0.0, 1.0))
        return tiles, (along, across, 0.0)
    # bridge: a narrow walk of tiles touching end to end
    width = TILE - 2.2 * d
    count = int(rng.integers(4, 8))
    tiles = [(TILE / 2 + i * TILE, 0.0, 0.0, TILE, width) for i in range(count)]
    return tiles, (count * TILE, 0.0, 0.0)


def _mover_module(kind, rng, d):
    """A moving platform between two fixed docks, in the module's frame: ``(tiles, movers,
    exit)``. A mover is a dict with its centre, size, motion and the coins riding above it."""
    tiles = [(DOCK / 2, 0.0, 0.0, DOCK, TILE, "dock")]
    up, coins = 0.0, []
    if kind == "ferry":
        # Carries along the way: at each end of the swing it is a small step from a dock.
        size = TILE - 1.2 * d
        span, step = 6.0 + 8.0 * d * rng.uniform(0.5, 1.0), 0.2 + 0.6 * d
        reach = (span - size) / 2
        gap = span + 2 * step
        centre, axis = (DOCK + gap / 2, 0.0, 0.0), (1.0, 0.0, 0.0)
        motion = ("ping_pong", axis, reach, (1.5 + 2.5 * d) / reach)
        coins = [(DOCK + gap / 2 + k * reach / 2, 0.0, 0.0) for k in (-1.0, 1.0)]
    elif kind == "slider":
        # Slides across the way: wait for it, jump on, jump off.
        size = TILE - 1.2 * d
        gap = size + 2 * (0.6 + 1.8 * d * rng.uniform(0.5, 1.0))
        reach = 2.5 + 3.0 * d
        centre = (DOCK + gap / 2, 0.0, 0.0)
        motion = ("ping_pong", (0.0, 1.0, 0.0), reach, (1.5 + 2.0 * d) / reach)
        coins = [centre]
    elif kind == "lift":
        size = TILE - 0.5
        gap = size + 0.6
        up = (1.0 if rng.random() < 0.6 else -1.0) * (2.0 + 4.0 * d * rng.uniform(0.5, 1.0))
        centre = (DOCK + gap / 2, 0.0, up / 2)
        motion = ("ping_pong", (0.0, 0.0, 1.0), abs(up) / 2, (1.5 + 1.5 * d) / (abs(up) / 2))
    else:  # spinner: a bar turning over the gap, a bridge twice a turn
        size = 8.0
        gap = size + 2 * (0.2 + 0.6 * d)
        centre = (DOCK + gap / 2, 0.0, 0.0)
        motion = ("rotate", (0.0, 0.0, 1.0), 0.0,
                  float(rng.choice((-1.0, 1.0))) * (0.4 + 0.5 * d))
        coins = [centre]
    sx, sw = (size, 3.0 - 1.2 * d) if kind == "spinner" else (size, size)
    mover = {"centre": centre, "size": (sx, sw), "motion": motion,
             "phase": float(rng.uniform(0.0, 2 * math.pi)), "coins": coins}
    tiles.append((DOCK + gap + DOCK / 2, 0.0, up, DOCK, TILE, "dock"))
    return tiles, [mover], (2 * DOCK + gap, 0.0, up)


def _overlaps(box, boxes):
    x0, x1, w0, w1 = box
    return any(x0 < b1 - 0.1 and x1 > b0 + 0.1 and w0 < c1 - 0.1 and w1 > c0 + 0.1
               for b0, b1, c0, c1 in boxes)


def layout(rng, difficulty, modules=None, moving=False):
    """Tiles ``(x, up, w, size_x, size_w, module)`` of a course starting at the origin, the
    moving platforms among them (empty unless `moving`) and the far end ``(x, w, up, ahead)``."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    count = modules or int(rng.integers(3, 7))
    placed, movers = [(0.0, 0.0, 0.0, 6.0, 6.0, "start")], []
    boxes = [(-3.0, 3.0, -3.0, 3.0)]
    cursor, heading = np.array([3.0, 0.0, 0.0]), 0  # x, w, up
    forward = ((1, 0), (0, 1), (-1, 0), (0, -1))
    names = MODULES + MOVERS if moving else MODULES
    made = 0
    for _ in range(count * 8):
        if made == count:
            break
        kind = names[int(rng.integers(len(names)))]
        if moving and not movers and made >= count - 2:
            kind = MOVERS[int(rng.integers(len(MOVERS)))]  # at least one moving platform
        turn = (heading + int(rng.choice((0, 1, 3), p=(0.5, 0.25, 0.25)))) % 4
        if kind in MOVERS:
            tiles, module_movers, end = _mover_module(kind, rng, d)
        else:
            tiles, end = _module(kind, rng, d)
            tiles, module_movers = [(*tile, kind) for tile in tiles], []
        ahead = np.array(forward[turn])
        side = np.array((-ahead[1], ahead[0]))
        lead = d * rng.uniform(0.0, 2.5)
        flat = lambda along, across: cursor[:2] + ahead * (along + lead) + side * across
        sizes = lambda along, across: (along, across) if ahead[0] else (across, along)
        new, new_movers, new_boxes = [], [], []
        for along, across, up, size_along, size_across, name in tiles:
            x, w = flat(along, across)
            sx, sw = sizes(size_along, size_across)
            new.append((float(x), float(cursor[2] + up), float(w), float(sx), float(sw), name))
            new_boxes.append((x - sx / 2, x + sx / 2, w - sw / 2, w + sw / 2))
        for mover in module_movers:
            along, across, up = mover["centre"]
            x, w = flat(along, across)
            sx, sw = sizes(*mover["size"])
            turned = lambda a, c: ahead * a + side * c
            name, axis, reach, speed = mover["motion"]
            world_axis = (*turned(axis[0], axis[1]), axis[2])  # x, w, up
            new_movers.append({
                "x": float(x), "up": float(cursor[2] + up), "w": float(w), "size": (sx, sw),
                "kind": name, "axis": tuple(float(v) for v in world_axis), "reach": reach,
                "speed": speed, "phase": mover["phase"],
                "coins": [(float(flat(a, c)[0]), float(cursor[2] + h), float(flat(a, c)[1]))
                          for a, c, h in mover["coins"]]})
            if name == "rotate":
                half_x = half_w = max(sx, sw) / 2
            else:
                half_x = sx / 2 + abs(world_axis[0]) * reach
                half_w = sw / 2 + abs(world_axis[1]) * reach
            new_boxes.append((x - half_x, x + half_x, w - half_w, w + half_w))
        if any(_overlaps(box, boxes) for box in new_boxes):
            continue
        placed += new
        movers += new_movers
        boxes += new_boxes
        cursor[:2] += ahead * (end[0] + lead) + side * end[1]
        cursor[2] += end[2]
        heading = turn
        made += 1
    return placed, movers, (float(cursor[0]), float(cursor[1]), float(cursor[2]), forward[heading])


def _tile_mesh(name, x, up, w, sx, sw, collapse):
    a, b = sx / 2, sw / 2
    corners = [(-a, -b), (a, -b), (a, b), (-a, b)]  # (x, w) in the action frame
    mesh = {"id": name, "position": _world(x, up, w),
            "vertices": [[round(cx, 3), 0.0, round(-cw, 3)] for cx, cw in corners],
            "triangles": [[0, 3, 2], [0, 2, 1]], "material": "stone"}
    if collapse:
        mesh["collapse"] = {"seconds": collapse, "shrink_to": 0.3}
    return mesh


def _mover_mesh(name, mover):
    sx, sw = mover["size"]
    mesh = _tile_mesh(name, mover["x"], mover["up"], mover["w"], sx, sw, None)
    x, w, up = mover["axis"]
    mesh["motion"] = {"kind": mover["kind"], "axis": _world(x, up, w),
                      "speed": round(mover["speed"], 4), "amplitude": round(mover["reach"], 3),
                      "phase": round(mover["phase"], 4)}
    return mesh


def course(seed, difficulty, modules=None, seconds=240.0, full=False):
    """A level document, deterministic in its arguments. `full` adds moving platforms and
    puts the star on a pad at the far end instead of at the start."""
    rng = np.random.default_rng(seed)
    d = float(np.clip(difficulty, 0.0, 1.0))
    tiles, movers, (end_x, end_w, end_up, ahead) = layout(rng, d, modules, moving=full)
    if full:
        goal = (end_x + 2.5 * ahead[0], end_up, end_w + 2.5 * ahead[1])
        tiles.append((*goal, 5.0, 5.0, "goal"))
    collapse_share = min(1.0, 1.1 * d * rng.uniform(0.5, 1.0) + 0.1)
    meshes, coins = [], []
    for index, (x, up, w, sx, sw, kind) in enumerate(tiles):
        collapse = None
        if kind not in ("start", "dock", "goal") and rng.random() < collapse_share:
            collapse = COLLAPSE_SECONDS
        meshes.append(_tile_mesh(f"tile_{index}", x, up, w, sx, sw, collapse))
        if kind in ("start", "goal"):
            continue
        for n in range(int(rng.choice((0, 1, 2), p=(0.15, 0.55, 0.3)))):
            cx = x + rng.uniform(-0.35, 0.35) * sx
            cw = w + rng.uniform(-0.35, 0.35) * sw
            coins.append({"id": f"coin_{index}_{n}", "kind": "purple_coin", "value": 1, "radius": 0.55,
                          "position": _world(cx, up + PICKUP_HEIGHT, cw)})
    for index, mover in enumerate(movers):
        meshes.append(_mover_mesh(f"mover_{index}", mover))
        for n, (cx, up, cw) in enumerate(mover["coins"]):
            coins.append({"id": f"coin_mover_{index}_{n}", "kind": "purple_coin", "value": 1,
                          "radius": 0.55, "position": _world(cx, up + PICKUP_HEIGHT, cw)})
    ups = [t[1] for t in tiles]
    xs = [t[0] for t in tiles]
    ws = [t[2] for t in tiles]
    low, high = min(ups), max(ups)
    spawn = {"position": _world(0.0, 0.6, 0.0), "yaw": 0.0}
    pad = (tiles[-1][0], tiles[-1][1] + 1.0, tiles[-1][2]) if full else (0.0, 1.0, 0.0)
    star = {"id": "star", "kind": "star", "value": 1, "radius": 0.75, "position": _world(*pad),
            "requires": {"purple_coins": len(coins)}, "spawn": {"trigger": "requirements", "at": "authored"}}
    clones = []
    if d > 0.4 and rng.random() < 0.7 * (d - 0.4) / 0.6:
        clones = [{"id": f"clone_{k}", "delay_seconds": 3.0 + 2.0 * k, "radius": 0.5, "kind": "damage"}
                  for k in range(int(rng.integers(1, 7)))]
    span = (max(xs) - min(xs) + 60, high - low + 40, max(ws) - min(ws) + 60)
    centre = ((max(xs) + min(xs)) / 2, (high + low) / 2, (max(ws) + min(ws)) / 2)
    corner = np.array(_world(*centre))
    half = np.array(span) / 2
    return {
        "schema_version": 1, "id": f"coin_course_{seed}", "name": f"Generated coin course {seed}",
        "physics_profile": "galaxy", "player_physics": copy.deepcopy(COURSE_RESPONSES),
        "metadata": {"generator": "tools/coin_courses.py", "seed": int(seed), "difficulty": d,
                     **({"full": True} if full else {})},
        "spawn": spawn, "max_steps": round(seconds * 30), "default_variant": "main",
        "variants": [{"id": "main", "name": "Coins", "spawn": spawn, "goal_star": "star"}],
        "bounds": {"min": (corner - half).round(2).tolist(), "max": (corner + half).round(2).tolist()},
        "gravity": {"mode": "uniform", "vector": [0, GRAVITY, 0], "retain_direction": True},
        "platforms": [], "meshes": meshes, "collectibles": coins + [star], "enemies": [],
        "hazards": [{"id": "void", "kind": "kill", "position": _world(centre[0], low - 8.0, centre[2]),
                     "size": [round(span[0], 1), 2.0, round(span[2], 1)]}],
        "clones": clones,
    }


# --- floor maps -----------------------------------------------------------------------------

def coins_of(level, variant):
    """Purple coin centres in the action frame, and the pickup distance."""
    coins = [c for c in level.get("collectibles", [])
             if c.get("kind") == "purple_coin" and (not c.get("variants") or variant in c["variants"])]
    where = np.asarray([c["position"] for c in coins], np.float32).reshape(-1, 3) * FLIP.astype(np.float32)
    return where, 0.45 + max((float(c.get("radius", 0.55)) for c in coins), default=0.55)


def floor_map(level, variant, pad=14.0):
    """The level's floor seen from above: ``(origin, height, tile, seconds)``.

    ``origin`` is the ``(x, w)`` of cell ``[0, 0]``, ``height`` (rows along w, columns along x)
    the highest walkable surface in each cell or NaN, ``tile`` the collapsing mesh that gives
    it or -1, and ``seconds`` each of those meshes' collapse time. Moving meshes are left out,
    as are lethal surfaces, which count as no floor.
    """
    spawn = np.asarray(level["spawn"]["position"]) * FLIP
    coins, _ = coins_of(level, variant)
    points = np.vstack([coins, spawn]) if len(coins) else spawn[None]
    origin = points[:, [0, 2]].min(0) - pad
    columns, rows = (np.ceil((points[:, [0, 2]].max(0) + pad - origin) / CELL).astype(int) + 1)
    height = np.full((rows, columns), -np.inf, np.float32)
    tile = np.full((rows, columns), -1, np.int32)
    seconds = []
    low, high = points[:, 1].min() - 8.0, points[:, 1].max() + 5.0
    for mesh in level.get("meshes", []):
        if mesh.get("motion") or (mesh.get("variants") and variant not in mesh["variants"]):
            continue
        local = np.asarray(mesh["vertices"], float) @ rotation(mesh.get("rotation") or (0, 0, 0)).T
        vertices = (local + np.asarray(mesh.get("position", (0, 0, 0)))) * FLIP
        collapse = mesh.get("collapse")
        index = -1
        if collapse:
            index = len(seconds)
            seconds.append(float(collapse.get("seconds", COLLAPSE_SECONDS)))
        labels = mesh.get("surfaces") or []
        for number, triangle in enumerate(mesh["triangles"]):
            if number < len(labels) and labels[number] in LETHAL:
                continue
            a, b, c = vertices[list(triangle)]
            normal = np.cross(b - a, c - a)
            area = np.linalg.norm(normal)
            if area < 1e-6 or abs(normal[1]) < 0.35 * area:
                continue
            x0, x1 = sorted((a[0], b[0], c[0]))[::2]
            w0, w1 = sorted((a[2], b[2], c[2]))[::2]
            i0, i1 = max(int((x0 - origin[0]) / CELL), 0), min(int((x1 - origin[0]) / CELL) + 2, columns)
            j0, j1 = max(int((w0 - origin[1]) / CELL), 0), min(int((w1 - origin[1]) / CELL) + 2, rows)
            if i0 >= i1 or j0 >= j1:
                continue
            px = origin[0] + CELL * np.arange(i0, i1)
            pw = origin[1] + CELL * np.arange(j0, j1)[:, None]
            det = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])
            if abs(det) < 1e-9:
                continue
            u = ((px - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (pw - a[2])) / det
            v = ((b[0] - a[0]) * (pw - a[2]) - (px - a[0]) * (b[2] - a[2])) / det
            inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1 + 1e-4)
            surface = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
            window = height[j0:j1, i0:i1]
            better = inside & (surface > window) & (surface >= low) & (surface <= high)
            window[better] = surface[better]
            tile[j0:j1, i0:i1][better] = index
    height[~np.isfinite(height)] = np.nan
    return origin.astype(np.float32), height, tile, np.asarray(seconds, np.float32)


# --- variations of an existing level ----------------------------------------------------------

def vary(level, variant, seed, keep=(0.35, 1.0)):
    """`level` with a subset of its coins, a start on another tile and other timings."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(level)
    entry = next(v for v in out["variants"] if v["id"] == variant)
    origin, height, _, _ = floor_map(level, variant)
    coins = [c for c in out["collectibles"] if c.get("kind") == "purple_coin"]
    # A start under one of the coins that has floor, so the course around it is the same one.
    where, _ = coins_of(level, variant)
    cells = np.floor((where[:, [0, 2]] - origin) / CELL + 0.5).astype(int)
    floored = [k for k, (i, j) in enumerate(cells) if np.isfinite(height[j, i])]
    if floored:
        k = int(rng.choice(floored))
        i, j = cells[k]
        position = _world(where[k, 0], float(height[j, i]) + 0.6, where[k, 2])
        entry["spawn"] = out["spawn"] = {"position": position, "yaw": float(rng.uniform(-math.pi, math.pi))}
    share = rng.uniform(*keep)
    kept = {id(c) for c in coins if rng.random() < share} or {id(coins[0])}
    out["collectibles"] = [c for c in out["collectibles"] if c.get("kind") != "purple_coin" or id(c) in kept]
    for item in out["collectibles"]:
        if item.get("requires", {}).get("purple_coins"):
            item["requires"]["purple_coins"] = min(item["requires"]["purple_coins"], len(kept))
    timing = rng.uniform(0.8, 1.25)
    for mesh in out["meshes"]:
        if mesh.get("collapse"):
            mesh["collapse"]["seconds"] *= timing
    stretch = rng.uniform(0.8, 1.5)
    for clone in out.get("clones", []):
        clone["delay_seconds"] *= stretch
    return out


def jitter_physics(level, seed, amount):
    """`level` with gravity, running and jumping scaled by random factors within `amount`."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(level)
    factor = lambda: float(rng.uniform(1.0 - amount, 1.0 + amount))
    gravity, run, jump = factor(), factor(), factor()
    out["gravity"]["vector"] = [v * gravity for v in out["gravity"]["vector"]]
    for field in out.get("gravity_fields", []):
        if "vector" in field:
            field["vector"] = [v * gravity for v in field["vector"]]
        if "strength" in field:
            field["strength"] *= gravity
    physics = out["player_physics"]
    ground = physics["ground_response"]
    for key in ("drive", "top_speed"):
        ground[key] *= run
    for name in ("stationary_jump_response", "double_jump_response"):
        physics[name]["launch_speed"] *= jump
    physics["running_jump_response"]["vertical"]["launch_speed"] *= jump
    for key in ("long_jump_speed", "long_jump_forward"):
        physics[key] *= jump
    out.setdefault("metadata", {})["physics_factors"] = {"gravity": gravity, "run": run, "jump": jump}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--difficulty", type=float, default=0.5)
    parser.add_argument("--full", action="store_true", help="moving platforms, star at the end")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    level = course(args.seed, args.difficulty, full=args.full)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(level), encoding="utf-8")
    coins = sum(c["kind"] == "purple_coin" for c in level["collectibles"])
    print(f"wrote {args.output}: {len(level['meshes'])} tiles, {coins} coins, {len(level['clones'])} clones")


if __name__ == "__main__":
    main()
