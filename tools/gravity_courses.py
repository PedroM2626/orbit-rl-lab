"""Procedural 3D gravity courses inspired by Center of the Universe.

Generates modular courses rich in local/radial gravity fields (spherical planetoids and
inverted/sideways uniform gravity zones), moving platforms (ping_pong shuttles, lifts,
and rotating spinners), patrolling enemies, and hazards/obstacles.

All coordinates are authored in meters (+Y background up, gravity [0, -25, 0]) using
native simulator schema fields documented in docs/LEVELS.md.

Examples:
    python tools/gravity_courses.py --seed 7 --difficulty 0.5 --segments 5 --output runs/grav_7.json --validate
    python tools/gravity_courses.py --seed 42 --difficulty 0.8 --segments 6 --output runs/grav_42.json --validate
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

NOTE = (
    "Procedurally generated original course for RL research. Not extracted from any "
    "commercial game or asset archive."
)

MODULE_KINDS = ("planetoid", "mover_gauntlet", "gravity_flip", "enemy_bridge", "mixed_orbit")
COUNTERS = ("priority", "coin", "enemy", "hazard", "mover")
SECTION_GROUPS = ("platforms", "gravity_fields", "waypoints", "collectibles", "enemies", "hazards")


def _vec(values: list[float] | tuple[float, ...]) -> list[float]:
    return [round(float(v), 4) for v in values]


def _add_box(
    level: dict[str, Any],
    pid: str,
    pos: list[float],
    size: list[float],
    material: str = "stone",
    motion: dict[str, Any] | None = None,
) -> None:
    item: dict[str, Any] = {
        "id": pid,
        "shape": "box",
        "position": _vec(pos),
        "size": _vec(size),
        "rotation": [0.0, 0.0, 0.0],
        "material": material,
    }
    if motion is not None:
        item["motion"] = motion
    level["platforms"].append(item)


def _add_sphere(
    level: dict[str, Any],
    pid: str,
    pos: list[float],
    radius: float,
    material: str = "planet",
) -> None:
    level["platforms"].append({
        "id": pid,
        "shape": "sphere",
        "position": _vec(pos),
        "radius": round(float(radius), 4),
        "size": _vec([radius * 2.0] * 3),
        "rotation": [0.0, 0.0, 0.0],
        "material": material,
    })


def _add_point_gravity(
    level: dict[str, Any],
    gid: str,
    center: list[float],
    radius: float,
    strength: float,
    priority: int,
) -> None:
    level["gravity_fields"].append({
        "id": gid,
        "kind": "point",
        "center": _vec(center),
        "radius": round(float(radius), 4),
        "strength": round(float(strength), 4),
        "priority": int(priority),
    })


def _add_uniform_gravity(
    level: dict[str, Any],
    gid: str,
    center: list[float],
    radius: float,
    vector: list[float],
    priority: int,
) -> None:
    strength = float(np.linalg.norm(vector))
    level["gravity_fields"].append({
        "id": gid,
        "kind": "uniform",
        "center": _vec(center),
        "radius": round(float(radius), 4),
        "vector": _vec(vector),
        "strength": round(strength, 4),
        "priority": int(priority),
    })


def _add_coin(level: dict[str, Any], cid: str, pos: list[float], value: int = 1) -> None:
    level["collectibles"].append({
        "id": cid,
        "kind": "coin",
        "position": _vec(pos),
        "radius": 0.38,
        "value": int(value),
    })


def _add_enemy(
    level: dict[str, Any],
    eid: str,
    pos: list[float],
    patrol: list[list[float]],
    speed: float,
    kind: str = "goomba",
    health: int = 1,
) -> None:
    level["enemies"].append({
        "id": eid,
        "kind": kind,
        "position": _vec(pos),
        "patrol": [_vec(p) for p in patrol],
        "speed": round(float(speed), 4),
        "radius": 0.55 if kind != "boss" else 1.25,
        "health": int(health),
        "stompable": True,
    })


def _add_hazard(
    level: dict[str, Any],
    hid: str,
    pos: list[float],
    size: list[float],
    kind: str = "spike",
) -> None:
    level["hazards"].append({
        "id": hid,
        "kind": kind,
        "position": _vec(pos),
        "size": _vec(size),
        "rotation": [0.0, 0.0, 0.0],
    })


def _add_waypoint(
    level: dict[str, Any],
    wid: str,
    pos: list[float],
    reward: float = 0.5,
    spawn: bool = False,
    respawn: bool = True,
) -> None:
    level["waypoints"].append({
        "id": wid,
        "position": _vec(pos),
        "radius": 2.2,
        "reward": round(float(reward), 4),
        "yaw": 0.0,
        "spawn": bool(spawn),
        "respawn": bool(respawn),
        "ordered": True,
        "variants": [],
    })


def _add_section(
    level: dict[str, Any],
    rng: np.random.Generator,
    s: int,
    kind: str,
    d: float,
    cursor: tuple[float, float, float],
    counters: dict[str, int],
    gravity_strength: float,
    with_checkpoints: bool,
) -> tuple[float, float, float]:
    """Append one module after `cursor`, the end of the solid before it, and return its own end."""
    cx, cy, cz = cursor
    priority, coin_idx, enemy_idx, haz_idx, mov_idx = (counters[k] for k in COUNTERS)
    gap = float(rng.uniform(1.6, 2.6) + 2.2 * d)
    dz = float(rng.uniform(-2.5, 2.5) * (0.4 + 0.6 * d))
    dy = float(rng.uniform(-1.0, 1.2) * (0.4 + 0.6 * d))
    if abs(cy + dy) > 8.0:
        dy = -dy * 0.6
    if abs(cz + dz) > 12.0:
        dz = -dz * 0.6

    if kind == "planetoid":
        r = float(rng.uniform(3.8, 5.2) - 0.8 * d)
        px = cx + min(gap, 2.4) + r
        py = cy + dy - r + 0.5  # top of sphere stays near path height
        pz = cz + dz
        _add_sphere(level, f"planet_{s}", [px, py, pz], r, material="planet")
        g_str = gravity_strength * float(rng.uniform(0.92, 1.12))
        _add_point_gravity(level, f"grav_planet_{s}", [px, py, pz], r + 3.0, g_str, priority)
        priority += 1

        # Coins along the top arc
        for off in (-1.2, 0.0, 1.2):
            angle = off / max(r, 1.0)
            _add_coin(
                level,
                f"coin_{coin_idx:03d}",
                [px + r * math.sin(angle), py + (r + 0.75) * math.cos(angle), pz],
            )
            coin_idx += 1

        # Optional hazard offset laterally
        if d >= 0.25 and rng.random() < 0.45 + 0.45 * d:
            side = 1.0 if rng.random() < 0.5 else -1.0
            _add_hazard(level, f"haz_{haz_idx:03d}", [px, py + r + 0.2, pz + side * r * 0.48], [1.1, 0.6, 1.1], "spike")
            haz_idx += 1

        # Optional patrolling enemy near top
        if d >= 0.20 and rng.random() < 0.5 + 0.4 * d:
            spd = 1.0 + 1.4 * d
            _add_enemy(
                level,
                f"enemy_{enemy_idx:03d}",
                [px, py + r + 0.55, pz - 0.8],
                [[px - 1.2, py + r + 0.55, pz - 0.8], [px + 1.2, py + r + 0.55, pz - 0.8]],
                speed=spd,
            )
            enemy_idx += 1

        _add_waypoint(level, f"wp_{s+1:02d}_{kind}", [px, py + r + 0.9, pz], reward=0.5, respawn=with_checkpoints)
        cx, cy, cz = px + r, py + r * 0.75, pz

    elif kind == "mover_gauntlet":
        # Entry dock with stabilizing downward gravity field (releases radial planetoid pull)
        dock_w = max(2.8, 4.4 - 1.0 * d)
        dx0 = cx + min(gap, 2.2) + dock_w * 0.5
        y0 = cy + dy
        z0 = cz + dz
        _add_box(level, f"dock_in_{s}", [dx0, y0 - 0.5, z0], [dock_w, 1.0, max(3.6, 5.0 - d)], material="stone")
        _add_uniform_gravity(level, f"grav_dock_in_{s}", [dx0, y0 + 1.5, z0], dock_w * 0.95 + 1.2, [0.0, -float(gravity_strength), 0.0], priority)
        priority += 1
        _add_waypoint(level, f"wp_{s+1:02d}_dock_in", [dx0, y0 + 0.9, z0], reward=0.25, respawn=with_checkpoints)
        cx = dx0 + dock_w * 0.5

        n_movers = 2 if d < 0.55 else 3
        for m in range(n_movers):
            mw = max(2.4, 4.2 - 1.3 * d)
            ml = max(2.4, 4.2 - 1.3 * d)
            mx = cx + 1.2 + 1.0 * d + mw * 0.5
            mode = str(rng.choice(("ferry", "lift", "slider", "spinner")))
            speed = float(rng.uniform(0.7, 1.3) + 1.1 * d)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            if mode == "ferry":
                motion = {"kind": "ping_pong", "axis": [1.0, 0.0, 0.0], "amplitude": round(1.0 + 1.2 * d, 3), "speed": round(speed, 4), "phase": round(phase, 4)}
            elif mode == "slider":
                motion = {"kind": "ping_pong", "axis": [0.0, 0.0, 1.0], "amplitude": round(1.2 + 1.6 * d, 3), "speed": round(speed, 4), "phase": round(phase, 4)}
            elif mode == "lift":
                motion = {"kind": "ping_pong", "axis": [0.0, 1.0, 0.0], "amplitude": round(0.8 + 1.3 * d, 3), "speed": round(speed, 4), "phase": round(phase, 4)}
            else:
                motion = {"kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": round((0.6 + 0.9 * d) * (1.0 if rng.random() < 0.5 else -1.0), 4), "phase": round(phase, 4)}
                mw = max(4.2, 5.4 - 0.8 * d)
                ml = max(2.4, 3.2 - 0.7 * d)

            _add_box(level, f"mover_{mov_idx:03d}", [mx, y0 - 0.4, z0], [mw, 0.8, ml], material="clockwork", motion=motion)
            _add_coin(level, f"coin_{coin_idx:03d}", [mx, y0 + 0.9, z0])
            coin_idx += 1
            mov_idx += 1
            cx = mx + mw * 0.5

        # Exit dock with optional hazard
        dx1 = cx + 1.3 + 0.8 * d + dock_w * 0.5
        _add_box(level, f"dock_out_{s}", [dx1, y0 - 0.5, z0], [dock_w, 1.0, max(3.6, 5.0 - d)], material="stone")
        if d >= 0.35 and rng.random() < 0.65:
            _add_hazard(level, f"haz_{haz_idx:03d}", [dx1, y0 + 0.25, z0 + 1.1], [1.1, 0.5, 1.1], "spike")
            haz_idx += 1
        _add_waypoint(level, f"wp_{s+1:02d}_{kind}", [dx1, y0 + 0.9, z0], reward=0.5, respawn=with_checkpoints)
        cx, cy, cz = dx1 + dock_w * 0.5, y0, z0

    elif kind == "gravity_flip":
        # Uniform sideways or mild tilted local gravity zone with solid platform & overhead/side guide
        slab_len = float(rng.uniform(8.0, 12.0))
        slab_w = max(4.0, 6.2 - 1.5 * d)
        sx = cx + min(gap, 2.5) + slab_len * 0.5
        sy = cy + dy
        sz = cz + dz
        _add_box(level, f"grav_slab_{s}", [sx, sy - 0.5, sz], [slab_len, 1.0, slab_w], material="metal")

        # Alternate between slight lateral tilt gravity and strong downward-sideways pull
        side_sign = 1.0 if rng.random() < 0.5 else -1.0
        lat_mag = round(gravity_strength * (0.28 + 0.28 * d), 3)
        g_vec = [0.0, -round(gravity_strength * 0.92, 3), side_sign * lat_mag]
        _add_uniform_gravity(level, f"grav_zone_{s}", [sx, sy + 2.0, sz], slab_len * 0.65, g_vec, priority)
        priority += 1

        # Moving obstacle/bridge across the middle of the tilted zone
        _add_box(
            level,
            f"mover_{mov_idx:03d}",
            [sx, sy + 1.6, sz],
            [1.8, 1.6, max(1.6, slab_w * 0.35)],
            material="clockwork",
            motion={"kind": "ping_pong", "axis": [0.0, 0.0, 1.0], "amplitude": round(slab_w * 0.35, 3), "speed": round(0.9 + 1.2 * d, 4), "phase": 0.0},
        )
        mov_idx += 1

        for frac in (-0.3, 0.0, 0.3):
            _add_coin(level, f"coin_{coin_idx:03d}", [sx + slab_len * frac, sy + 0.7, sz])
            coin_idx += 1

        _add_hazard(level, f"haz_{haz_idx:03d}", [sx, sy + 0.25, sz + side_sign * (slab_w * 0.34)], [slab_len * 0.55, 0.5, 0.9], "spike")
        haz_idx += 1
        _add_waypoint(level, f"wp_{s+1:02d}_{kind}", [sx + slab_len * 0.38, sy + 0.9, sz], reward=0.5, respawn=with_checkpoints)
        cx, cy, cz = sx + slab_len * 0.5, sy, sz

    elif kind == "enemy_bridge":
        blen = float(rng.uniform(10.0, 15.0))
        bw = max(3.6, 5.8 - 1.6 * d)
        bx = cx + min(gap, 2.8) + blen * 0.5
        by = cy + dy
        bz = cz + dz
        _add_box(level, f"bridge_{s}", [bx, by - 0.5, bz], [blen, 1.0, bw], material="stone")

        n_enemies = 1 if d < 0.45 else (2 if d < 0.85 else 3)
        for e in range(n_enemies):
            frac = -0.3 + 0.6 * (e / max(1, n_enemies - 1)) if n_enemies > 1 else 0.0
            ex = bx + blen * frac
            ez_span = max(0.8, bw * 0.34)
            _add_enemy(
                level,
                f"enemy_{enemy_idx:03d}",
                [ex, by + 0.55, bz],
                [[ex, by + 0.55, bz - ez_span], [ex, by + 0.55, bz + ez_span]],
                speed=1.1 + 1.5 * d,
            )
            enemy_idx += 1
            _add_coin(level, f"coin_{coin_idx:03d}", [ex, by + 0.85, bz])
            coin_idx += 1

        _add_hazard(level, f"haz_{haz_idx:03d}", [bx, by + 0.25, bz + (bw * 0.35 if rng.random() < 0.5 else -bw * 0.35)], [1.4, 0.5, 1.0], "spike")
        haz_idx += 1
        _add_waypoint(level, f"wp_{s+1:02d}_{kind}", [bx + blen * 0.4, by + 0.9, bz], reward=0.5, respawn=with_checkpoints)
        cx, cy, cz = bx + blen * 0.5, by, bz

    else:  # mixed_orbit: planetoid flanked by a moving shuttle and patrolling enemy
        r = float(rng.uniform(3.5, 4.6) - 0.5 * d)
        px = cx + min(gap, 2.4) + r
        py = cy + dy - r + 0.5
        pz = cz + dz
        _add_sphere(level, f"orbit_planet_{s}", [px, py, pz], r, material="planet")
        _add_point_gravity(level, f"grav_orbit_{s}", [px, py, pz], r + 3.0, gravity_strength * 1.05, priority)
        priority += 1

        shuttle_x = px + r + 2.8 + 1.0 * d
        shuttle_y = py + r * 0.55
        _add_box(
            level,
            f"mover_{mov_idx:03d}",
            [shuttle_x, shuttle_y - 0.4, pz],
            [max(2.6, 3.8 - d), 0.8, max(2.6, 3.8 - d)],
            material="clockwork",
            motion={"kind": "ping_pong", "axis": [0.0, 1.0, 0.0], "amplitude": round(1.2 + 1.0 * d, 3), "speed": round(0.9 + 1.0 * d, 4), "phase": 0.0},
        )
        mov_idx += 1

        _add_enemy(
            level,
            f"enemy_{enemy_idx:03d}",
            [px, py + r + 0.55, pz],
            [[px - 1.3, py + r + 0.55, pz], [px + 1.3, py + r + 0.55, pz]],
            speed=1.0 + 1.3 * d,
        )
        enemy_idx += 1
        _add_coin(level, f"coin_{coin_idx:03d}", [px, py + r + 0.9, pz])
        coin_idx += 1
        _add_coin(level, f"coin_{coin_idx:03d}", [shuttle_x, shuttle_y + 0.9, pz])
        coin_idx += 1

        _add_waypoint(level, f"wp_{s+1:02d}_{kind}", [shuttle_x, shuttle_y + 1.0, pz], reward=0.5, respawn=with_checkpoints)
        cx, cy, cz = shuttle_x + 2.0, shuttle_y, pz

    counters.update(zip(COUNTERS, (priority, coin_idx, enemy_idx, haz_idx, mov_idx)))
    return cx, cy, cz


def _new_ids(level: dict[str, Any], seen: set[str]) -> list[str]:
    """Names added to the level since the last call."""
    fresh = [o["id"] for group in SECTION_GROUPS for o in level[group] if o["id"] not in seen]
    seen.update(fresh)
    return fresh


def generate_gravity_course(
    seed: int,
    difficulty: float = 0.5,
    *,
    segments: int = 5,
    profile: str = "galaxy",
    gravity_strength: float = 25.0,
    with_checkpoints: bool = True,
    require_coins: bool = False,
    module_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a deterministic gravity- and mover-rich course JSON dict."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    rng = np.random.default_rng(seed)

    n_segments = max(2, int(segments))
    level: dict[str, Any] = {
        "schema_version": 1,
        "id": f"gravity_course_{seed}",
        "name": f"Gravity Course {seed} (d={d:.2f})",
        "game": "Original (Center-inspired)",
        "description": (
            "Procedural course with local/radial gravity fields, moving platforms, "
            "patrolling enemies, and hazards."
        ),
        "physics_profile": profile,
        "provenance": {
            "kind": "original_procedural",
            "fidelity": "mechanics_inspired",
            "notice": NOTE,
            "sources": [],
        },
        "spawn": {"position": [0.0, 0.7, 0.0], "yaw": 0.0},
        "bounds": {"min": [-20.0, -30.0, -30.0], "max": [120.0, 35.0, 30.0]},
        "max_steps": max(1800, round((3600 + 600 * n_segments) * (1.0 - 0.25 * d))),
        "default_variant": "main",
        "variants": [
            {
                "id": "main",
                "name": "Reach the star",
                "time_scale": round(1.0 + 0.35 * d, 4),
                "goal_star": "main_star",
            }
        ],
        "gravity": {"mode": "uniform", "vector": [0.0, -float(gravity_strength), 0.0]},
        "gravity_fields": [],
        "platforms": [],
        "waypoints": [],
        "collectibles": [],
        "enemies": [],
        "hazards": [],
        "goals": [],
        "metadata": {
            "units": "meters",
            "angles": "radians",
            "up_axis": "+Y",
            "exact_original_geometry": False,
            "generator": "tools/gravity_courses.py",
            "seed": int(seed),
            "difficulty": round(d, 4),
            "segments": n_segments,
            "modules": [],
        },
    }

    # Start runway
    _add_box(level, "start_pad", [2.0, -0.5, 0.0], [10.0, 1.0, 7.0], material="stone")
    _add_waypoint(level, "wp_00_start", [0.0, 0.7, 0.0], reward=0.0, spawn=True, respawn=True)

    # Cursor tracks the front edge (x, y_top, z) of the previous solid surface.
    cx, cy, cz = 7.0, 0.0, 0.0
    counters = {**dict.fromkeys(COUNTERS, 0), "priority": 10}
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    _new_ids(level, seen)

    # Prepare module selection probabilities (guarantee gravity & movers appear)
    if module_weights:
        probs = np.array([max(0.0, float(module_weights.get(k, 1.0))) for k in MODULE_KINDS], dtype=float)
    else:
        probs = np.array([1.4, 1.3, 1.0, 0.9, 1.3], dtype=float)
    if probs.sum() <= 0:
        probs = np.ones(len(MODULE_KINDS), dtype=float)
    probs /= probs.sum()

    chosen_modules: list[str] = []
    for s in range(n_segments):
        if s == 0:
            kind = "planetoid"
        elif s == 1:
            kind = "mover_gauntlet"
        else:
            kind = str(rng.choice(MODULE_KINDS, p=probs))
        chosen_modules.append(kind)

        entry = (cx, cy, cz)
        cx, cy, cz = _add_section(level, rng, s, kind, d, entry, counters, gravity_strength, with_checkpoints)
        sections.append({"kind": kind, "difficulty": round(d, 4), "entry": _vec(entry), "exit": _vec((cx, cy, cz)),
                         "ids": _new_ids(level, seen)})

    priority, coin_idx, enemy_idx = counters["priority"], counters["coin"], counters["enemy"]
    # Final stabilizing arena + star
    arena_w = 10.0
    ax = cx + 2.8 + arena_w * 0.5
    ay = cy
    az = cz
    _add_box(level, "goal_arena", [ax, ay - 0.5, az], [arena_w, 1.0, 9.0], material="grass")
    _add_uniform_gravity(level, "grav_goal_arena", [ax, ay + 2.0, az], 9.5, [0.0, -float(gravity_strength), 0.0], priority + 10)

    if d >= 0.65:
        _add_enemy(
            level,
            f"enemy_{enemy_idx:03d}",
            [ax - 1.5, ay + 0.55, az],
            [[ax - 2.0, ay + 0.55, az - 2.2], [ax - 2.0, ay + 0.55, az + 2.2]],
            speed=1.4 + 1.0 * d,
            kind="goomba",
        )
        enemy_idx += 1

    star_pos = [ax + 1.8, ay + 1.0, az]
    reqs: dict[str, int] = {}
    if require_coins and coin_idx > 0:
        reqs["coins"] = max(1, coin_idx // 2)
    level["collectibles"].append({
        "id": "main_star",
        "kind": "star",
        "position": _vec(star_pos),
        "radius": 0.65,
        "value": 1,
        "variants": ["main"],
        "requires": reqs,
    })
    level["goals"].append({"id": "main_goal", "star_id": "main_star", "description": "Reach the star"})

    # Compute tight-but-generous world bounds around generated geometry
    all_pts = [np.asarray(p["position"], dtype=float) for p in level["platforms"]]
    all_pts.append(np.asarray(star_pos, dtype=float))
    arr = np.vstack(all_pts)
    pad = np.array([22.0, 22.0, 22.0])
    level["bounds"] = {
        "min": _vec((arr.min(axis=0) - pad).tolist()),
        "max": _vec((arr.max(axis=0) + pad).tolist()),
    }
    level["metadata"]["modules"] = chosen_modules
    level["metadata"]["sections"] = sections
    level["metadata"]["counts"] = {
        "platforms": len(level["platforms"]),
        "gravity_fields": len(level["gravity_fields"]),
        "moving_platforms": sum(1 for p in level["platforms"] if p.get("motion")),
        "enemies": len(level["enemies"]),
        "hazards": len(level["hazards"]),
        "coins": coin_idx,
        "waypoints": len(level["waypoints"]),
    }
    return level


def validate_with_sim(level_path: Path, steps: int = 40) -> dict[str, Any]:
    """Load the generated course in the Rust BatchEnv and run a finite-value smoke check."""
    from mario_rl import BatchEnv

    with BatchEnv(str(level_path), num_envs=4) as env:
        obs, _ = env.reset(seed=0)
        if not np.all(np.isfinite(obs)):
            raise RuntimeError("Non-finite observation on reset")
        actions = np.zeros((4, 5), dtype=np.float32)
        actions[:, 0] = 0.7
        for t in range(steps):
            actions[:, 2] = 1.0 if t % 12 == 0 else 0.0
            obs, reward, terminated, truncated, _ = env.step(actions)
            if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(reward)):
                raise RuntimeError(f"Non-finite output at step {t}")
            done = terminated | truncated
            if done.any():
                env.reset_done(done, seed=t + 1)
    return {"ok": True, "steps": steps, "obs_shape": list(obs.shape)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--difficulty", type=float, default=0.5)
    parser.add_argument("--segments", type=int, default=5)
    parser.add_argument("--profile", choices=("galaxy", "mario64", "sunshine"), default="galaxy")
    parser.add_argument("--gravity-strength", type=float, default=25.0)
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--require-coins", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    level = generate_gravity_course(
        seed=args.seed,
        difficulty=args.difficulty,
        segments=args.segments,
        profile=args.profile,
        gravity_strength=args.gravity_strength,
        with_checkpoints=not args.no_checkpoints,
        require_coins=args.require_coins,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(level, indent=2), encoding="utf-8")
    summary: dict[str, Any] = {"output": str(args.output), "counts": level["metadata"]["counts"], "modules": level["metadata"]["modules"]}
    if args.validate:
        summary["validation"] = validate_with_sim(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
