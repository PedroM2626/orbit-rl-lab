"""General-purpose difficulty escalator for any simulator level JSON.

Takes an existing level (authored box/sphere course or imported mesh course) and produces
a harder version at a continuous difficulty ``d`` in ``[0.0, 1.0]`` (or a curriculum ladder
of multiple levels). All mutations use native simulator fields documented in
``docs/LEVELS.md`` and record their exact parameters under ``metadata.escalation``.

Protected spawn and goal geometry is detected via world-space AABB checks so that a player
always starts and finishes on solid, unaltered ground.

Examples:
    python tools/escalate_difficulty.py levels/tutorial.json --difficulty 0.6 --output runs/tutorial_hard.json --validate
    python tools/escalate_difficulty.py levels/sweet_sweet.json --preset extreme --output runs/sweet_extreme.json --validate
    python tools/escalate_difficulty.py levels/twisty_trials.json --ladder 0.25,0.5,0.75,1.0 --out-dir runs/twisty_ladder --validate

This tool never guarantees solvability for arbitrary levels and difficulty settings.
Validate reachability separately before drawing conclusions about RL performance or fairness.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

PRESETS: dict[str, float] = {
    "easy": 0.15,
    "normal": 0.35,
    "hard": 0.60,
    "extreme": 0.85,
    "kaizo": 1.00,
}

LETHAL_SURFACES = frozenset({
    "SURFACE_SINK_DEATH_MUD",
    "SURFACE_BURNING",
    "SURFACE_DEATH_PLANE",
    "SURFACE_INSTANT_QUICKSAND",
})

GOAL_KINDS = frozenset({"star", "grand_star", "finish"})


def _euler_matrix(rotation: list[float] | tuple[float, float, float]) -> np.ndarray:
    """XYZ Euler rotation matrix matching simulator composition."""
    rx, ry, rz = float(rotation[0]), float(rotation[1]), float(rotation[2])
    cx, cy, cz = math.cos(rx), math.cos(ry), math.cos(rz)
    sx, sy, sz = math.sin(rx), math.sin(ry), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mx @ my @ mz


def _protected_points(level: dict[str, Any]) -> list[np.ndarray]:
    """World-space spawn, spawn-waypoint, and goal positions that must stay solid."""
    points: list[np.ndarray] = []
    spawn = level.get("spawn")
    if isinstance(spawn, dict) and spawn.get("position"):
        points.append(np.asarray(spawn["position"], dtype=float))

    waypoint_by_id = {
        w.get("id"): w for w in level.get("waypoints", []) if isinstance(w, dict)
    }
    for wp in waypoint_by_id.values():
        if wp.get("spawn") and wp.get("position"):
            points.append(np.asarray(wp["position"], dtype=float))

    goal_ids: set[str] = set()
    for variant in level.get("variants", []):
        if not isinstance(variant, dict):
            continue
        v_spawn = variant.get("spawn")
        if isinstance(v_spawn, dict) and v_spawn.get("position"):
            points.append(np.asarray(v_spawn["position"], dtype=float))
        wp_id = variant.get("spawn_waypoint")
        if wp_id in waypoint_by_id and waypoint_by_id[wp_id].get("position"):
            points.append(np.asarray(waypoint_by_id[wp_id]["position"], dtype=float))
        if variant.get("goal_star"):
            goal_ids.add(str(variant["goal_star"]))

    for item in level.get("collectibles", []):
        if not isinstance(item, dict) or not item.get("position"):
            continue
        if item.get("kind") in GOAL_KINDS or item.get("id") in goal_ids:
            points.append(np.asarray(item["position"], dtype=float))

    return points


def _aabb_contains_any(
    lo: np.ndarray,
    hi: np.ndarray,
    points: list[np.ndarray],
    margin_xz: float = 1.0,
    margin_y: float = 2.5,
) -> bool:
    for pt in points:
        if (
            lo[0] - margin_xz <= pt[0] <= hi[0] + margin_xz
            and lo[2] - margin_xz <= pt[2] <= hi[2] + margin_xz
            and lo[1] - margin_y <= pt[1] <= hi[1] + margin_y
        ):
            return True
    return False


def _platform_aabb(plat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(plat.get("position", [0.0, 0.0, 0.0]), dtype=float)
    shape = plat.get("shape", "box")
    if shape == "sphere":
        r = float(plat.get("radius", 1.0))
        half = np.array([r, r, r], dtype=float)
    else:
        size = np.asarray(plat.get("size", [1.0, 1.0, 1.0]), dtype=float)
        half = np.abs(size) * 0.5
        rot = plat.get("rotation")
        if rot and any(abs(float(a)) > 1e-6 for a in rot):
            r_mat = np.abs(_euler_matrix(rot))
            half = r_mat @ half
    return pos - half, pos + half


def _mesh_aabb(mesh: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    verts = mesh.get("vertices")
    if not verts:
        return None
    v = np.asarray(verts, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        return None
    rot = mesh.get("rotation")
    if rot and any(abs(float(a)) > 1e-6 for a in rot):
        v = v @ _euler_matrix(rot).T
    pos = np.asarray(mesh.get("position", [0.0, 0.0, 0.0]), dtype=float)
    v = v + pos
    return v.min(axis=0), v.max(axis=0)


def _up_axis_index(level: dict[str, Any]) -> int:
    """Index of the dominant gravity axis (typically 1 for Y-up/Y-down)."""
    vec = (level.get("gravity") or {}).get("vector") or [0.0, -25.0, 0.0]
    arr = [abs(float(c)) for c in vec]
    return int(np.argmax(arr)) if any(arr) else 1


def _horizontal_axes(up_idx: int) -> tuple[int, int]:
    return tuple(i for i in (0, 1, 2) if i != up_idx)  # type: ignore[return-value]


def _box_to_mesh(plat: dict[str, Any]) -> dict[str, Any]:
    """Convert an axis-aligned or rotated box platform into an equivalent 12-triangle mesh.

    It keeps its name, which the sections of a generated course use to find it.
    """
    sx, sy, sz = (float(v) for v in plat.get("size", [1.0, 1.0, 1.0]))
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    vertices = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ]
    # Outward-facing CCW triangles for all 6 box faces.
    triangles = [
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
        [0, 1, 5], [0, 5, 4],  # -Y
        [3, 7, 6], [3, 6, 2],  # +Y
    ]
    mesh: dict[str, Any] = {
        "id": plat.get("id", "box"),
        "position": list(plat.get("position", [0.0, 0.0, 0.0])),
        "rotation": list(plat.get("rotation", [0.0, 0.0, 0.0])),
        "vertices": [[round(c, 4) for c in v] for v in vertices],
        "triangles": triangles,
        "material": plat.get("material", "stone"),
    }
    if plat.get("variants"):
        mesh["variants"] = list(plat["variants"])
    return mesh


def escalate_level(
    level: dict[str, Any],
    difficulty: float,
    *,
    seed: int = 0,
    enable_time: bool = True,
    enable_shrink: bool = True,
    enable_motion: bool = True,
    enable_collapse: bool = True,
    enable_clones: bool = True,
    enable_enemies: bool = True,
    enable_ice: bool = False,
    enable_gravity: bool = False,
    boxes_to_meshes: bool = False,
    strip_checkpoints: bool = False,
    kill_clones: bool = False,
    min_platform_size: float = 1.6,
) -> dict[str, Any]:
    """Return a deep-copied, escalated version of ``level`` for ``difficulty`` in [0, 1]."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(level)
    protected = _protected_points(out)
    up_idx = _up_axis_index(out)
    h0, h1 = _horizontal_axes(up_idx)

    stats: dict[str, Any] = {
        "tool": "tools/escalate_difficulty.py",
        "source_id": level.get("id", "unknown"),
        "difficulty": round(d, 4),
        "seed": int(seed),
        "protected_points": len(protected),
        "time_scale_multiplier": 1.0,
        "max_steps_before": out.get("max_steps"),
        "max_steps_after": out.get("max_steps"),
        "platforms_shrunk": 0,
        "platforms_accelerated": 0,
        "platforms_animated": 0,
        "boxes_converted_to_meshes": 0,
        "meshes_collapsed": 0,
        "meshes_iced": 0,
        "enemies_accelerated": 0,
        "clones_added": 0,
        "checkpoints_stripped": 0,
        "gravity_multiplier": 1.0,
        "notes": [],
    }

    if d <= 0.0:
        out.setdefault("metadata", {})["escalation"] = stats
        return out

    # 1. Temporal pressure: variant time_scale and episode step budget.
    if enable_time:
        ts_mult = 1.0 + 0.85 * d  # up to 1.85x mechanism speed at d=1.0
        stats["time_scale_multiplier"] = round(ts_mult, 4)
        for variant in out.get("variants", []):
            if not isinstance(variant, dict):
                continue
            base_ts = float(variant.get("time_scale", 1.0))
            variant["time_scale"] = round(base_ts * ts_mult, 4)
            if "max_steps" in variant and variant["max_steps"]:
                v_steps = int(variant["max_steps"])
                variant["max_steps"] = max(300, round(v_steps * (1.0 - 0.35 * d)))

        if "max_steps" in out and out["max_steps"]:
            base_steps = int(out["max_steps"])
            new_steps = max(300, round(base_steps * (1.0 - 0.35 * d)))
            out["max_steps"] = new_steps
            stats["max_steps_after"] = new_steps

    # 2. Platforms (boxes): shrink horizontal footprint, speed up or add motion.
    shrink_factor = 1.0 - 0.42 * d  # down to 58% horizontal width at d=1.0
    motion_add_prob = 0.0 if d < 0.35 else min(0.45, 0.55 * (d - 0.30))

    for plat in out.get("platforms", []):
        if not isinstance(plat, dict):
            continue
        lo, hi = _platform_aabb(plat)
        is_protected = _aabb_contains_any(lo, hi, protected)

        # Speed up existing moving platforms even if protected (Wait: avoid breaking spawn start)
        if enable_motion and plat.get("motion") and not is_protected:
            motion = plat["motion"]
            if "speed" in motion:
                motion["speed"] = round(float(motion["speed"]) * (1.0 + 0.6 * d), 4)
                stats["platforms_accelerated"] += 1
            if motion.get("kind") == "ping_pong" and "amplitude" in motion:
                motion["amplitude"] = round(float(motion["amplitude"]) * (1.0 + 0.25 * d), 4)

        if is_protected:
            continue

        if enable_shrink and plat.get("shape", "box") == "box" and isinstance(plat.get("size"), list):
            size = [float(x) for x in plat["size"]]
            changed = False
            for ax in (h0, h1):
                if size[ax] > min_platform_size:
                    new_val = max(min_platform_size, size[ax] * shrink_factor)
                    if new_val < size[ax] - 1e-4:
                        size[ax] = round(new_val, 4)
                        changed = True
            if changed:
                plat["size"] = size
                stats["platforms_shrunk"] += 1

        if (
            enable_motion
            and not plat.get("motion")
            and plat.get("shape", "box") == "box"
            and rng.random() < motion_add_prob
        ):
            axis = [0.0, 0.0, 0.0]
            axis[h1 if rng.random() < 0.65 else h0] = 1.0
            amp = round(float(rng.uniform(0.5, 1.4)) * (0.4 + 0.8 * d), 3)
            speed = round(float(rng.uniform(0.6, 1.3)) * (0.7 + 0.9 * d), 3)
            plat["motion"] = {
                "kind": "ping_pong",
                "axis": axis,
                "amplitude": amp,
                "speed": speed,
                "phase": round(float(rng.uniform(0.0, 2.0 * math.pi)), 4),
            }
            stats["platforms_animated"] += 1

    # 3. Optional box -> mesh conversion so authored box courses can use collapse/ice.
    meshes = list(out.get("meshes") or [])
    if boxes_to_meshes and out.get("platforms"):
        remaining_platforms: list[dict[str, Any]] = []
        for plat in out["platforms"]:
            if not isinstance(plat, dict):
                continue
            lo, hi = _platform_aabb(plat)
            is_protected = _aabb_contains_any(lo, hi, protected)
            if (
                not is_protected
                and not plat.get("motion")
                and plat.get("shape", "box") == "box"
                and isinstance(plat.get("size"), list)
            ):
                meshes.append(_box_to_mesh(plat))
                stats["boxes_converted_to_meshes"] += 1
            else:
                remaining_platforms.append(plat)
        out["platforms"] = remaining_platforms
        out["meshes"] = meshes

    # 4. Meshes: collapse countdowns and optional slippery/ice surface labels.
    if enable_collapse and not meshes and out.get("platforms"):
        stats["notes"].append(
            "Level uses box platforms (no meshes); pass --boxes-to-meshes to enable 'collapse'/'--ice' on static boxes."
        )

    collapse_prob = 0.0 if d < 0.2 else min(0.75, 0.85 * (d - 0.15))
    collapse_seconds = max(0.75, round(2.8 - 1.7 * d, 3))

    for mesh in meshes:
        if not isinstance(mesh, dict):
            continue
        bounds = _mesh_aabb(mesh)
        is_protected = bounds is not None and _aabb_contains_any(bounds[0], bounds[1], protected)

        if enable_motion and mesh.get("motion") and not is_protected:
            motion = mesh["motion"]
            if "speed" in motion:
                motion["speed"] = round(float(motion["speed"]) * (1.0 + 0.6 * d), 4)
                stats["platforms_accelerated"] += 1

        if (
            enable_collapse
            and not is_protected
            and not mesh.get("motion")
            and not mesh.get("collapse")
            and not mesh.get("assembly")
            and not mesh.get("require_signal")
            and not mesh.get("block_signal")
            and rng.random() < collapse_prob
        ):
            mesh["collapse"] = {
                "seconds": collapse_seconds,
                "shrink_to": 0.3,
            }
            stats["meshes_collapsed"] += 1

        if enable_ice and not is_protected and mesh.get("triangles"):
            tri_count = len(mesh["triangles"])
            existing = list(mesh.get("surfaces") or ["SURFACE_DEFAULT"] * tri_count)
            target_label = "SURFACE_VERY_SLIPPERY" if d >= 0.7 else "SURFACE_SLIPPERY"
            changed = False
            for i in range(min(tri_count, len(existing))):
                if existing[i] not in LETHAL_SURFACES:
                    existing[i] = target_label
                    changed = True
            if changed:
                mesh["surfaces"] = existing
                stats["meshes_iced"] += 1

    # 4. Enemies: scale patrol speed along authored paths.
    if enable_enemies:
        enemy_mult = 1.0 + 0.75 * d
        for enemy in out.get("enemies", []):
            if not isinstance(enemy, dict):
                continue
            if "speed" in enemy:
                enemy["speed"] = round(float(enemy["speed"]) * enemy_mult, 4)
                stats["enemies_accelerated"] += 1

    # 5. Replay clones (Cosmic Clone pressure).
    if enable_clones and d >= 0.35:
        existing_clones = list(out.get("clones") or [])
        n_clones = 1 if d < 0.6 else (2 if d <= 0.85 else 3)
        base_delay = max(2.2, 5.5 - 2.8 * d)
        kind = "kill" if (kill_clones or d >= 0.999) else "damage"
        for k in range(n_clones):
            existing_clones.append({
                "id": f"esc_clone_{k}",
                "delay_seconds": round(base_delay + 1.8 * k, 3),
                "radius": round(0.45 + 0.15 * d, 3),
                "kind": kind,
            })
            stats["clones_added"] += 1
        out["clones"] = existing_clones

    # 6. Optional gravity escalation.
    if enable_gravity:
        grav_mult = 1.0 + 0.20 * d
        stats["gravity_multiplier"] = round(grav_mult, 4)
        gravity = out.get("gravity")
        if isinstance(gravity, dict) and isinstance(gravity.get("vector"), list):
            gravity["vector"] = [round(float(v) * grav_mult, 5) for v in gravity["vector"]]
        for field in out.get("gravity_fields", []):
            if not isinstance(field, dict):
                continue
            if isinstance(field.get("vector"), list):
                field["vector"] = [round(float(v) * grav_mult, 5) for v in field["vector"]]
            if "strength" in field:
                field["strength"] = round(float(field["strength"]) * grav_mult, 5)

    # 7. Optional checkpoint stripping.
    if strip_checkpoints:
        for wp in out.get("waypoints", []):
            if isinstance(wp, dict) and wp.get("respawn") and not wp.get("spawn"):
                wp["respawn"] = False
                stats["checkpoints_stripped"] += 1

    # Annotate identity and provenance.
    tag = f"esc_{int(round(d * 100)):03d}"
    out["id"] = f"{level.get('id', 'level')}_{tag}"
    out["name"] = f"{level.get('name', level.get('id', 'Level'))} (difficulty {d:.2f})"
    out.setdefault("metadata", {})["escalation"] = stats
    return out


def validate_with_sim(level_path: Path, steps: int = 30) -> dict[str, Any]:
    """Load the generated level in the Rust BatchEnv simulator and run a short smoke test."""
    from mario_rl import BatchEnv

    with BatchEnv(str(level_path), num_envs=4) as env:
        obs, _ = env.reset(seed=0)
        if not np.all(np.isfinite(obs)):
            raise RuntimeError("Non-finite observation on reset")
        actions = np.zeros((4, 5), dtype=np.float32)
        actions[:, 0] = 0.5
        total_reward = 0.0
        for t in range(steps):
            actions[:, 2] = 1.0 if t % 12 == 0 else 0.0
            obs, reward, terminated, truncated, _ = env.step(actions)
            if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(reward)):
                raise RuntimeError(f"Non-finite output at step {t}")
            total_reward += float(np.sum(reward))
            done = terminated | truncated
            if done.any():
                env.reset_done(done, seed=t + 1)
    return {"ok": True, "steps": steps, "obs_shape": list(obs.shape), "reward_sum": round(total_reward, 4)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Input level JSON path.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--difficulty", type=float, default=None, help="Difficulty in [0.0, 1.0].")
    group.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None, help="Named difficulty preset.")
    group.add_argument(
        "--ladder",
        type=str,
        default=None,
        help="Comma-separated difficulties for a curriculum ladder, e.g. 0.25,0.5,0.75,1.0",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (single-level mode).")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (--ladder mode).")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for deterministic mutations.")
    parser.add_argument("--no-time", action="store_true", help="Disable time_scale/max_steps escalation.")
    parser.add_argument("--no-shrink", action="store_true", help="Disable platform horizontal shrinking.")
    parser.add_argument("--no-motion", action="store_true", help="Disable platform speed-up and new motion.")
    parser.add_argument("--no-collapse", action="store_true", help="Disable mesh collapse escalation.")
    parser.add_argument("--no-clones", action="store_true", help="Disable replay clone spawning.")
    parser.add_argument("--no-enemies", action="store_true", help="Disable enemy speed scaling.")
    parser.add_argument("--ice", action="store_true", help="Apply slippery surface labels to non-protected meshes.")
    parser.add_argument("--boxes-to-meshes", action="store_true", help="Convert eligible static non-protected box platforms to 12-triangle meshes so collapse/ice apply.")
    parser.add_argument("--gravity", action="store_true", help="Increase gravity strength with difficulty.")
    parser.add_argument("--strip-checkpoints", action="store_true", help="Disable non-spawn respawn waypoints.")
    parser.add_argument("--kill-clones", action="store_true", help="Make added clones lethal instead of damaging.")
    parser.add_argument("--min-platform-size", type=float, default=1.6, help="Minimum horizontal box width in meters.")
    parser.add_argument("--validate", action="store_true", help="Load and step each output in the Rust BatchEnv.")
    parser.add_argument("--dry-run", action="store_true", help="Print stats without writing files.")
    return parser.parse_args()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    level = json.loads(args.input.read_text(encoding="utf-8"))
    common = dict(
        seed=args.seed,
        enable_time=not args.no_time,
        enable_shrink=not args.no_shrink,
        enable_motion=not args.no_motion,
        enable_collapse=not args.no_collapse,
        enable_clones=not args.no_clones,
        enable_enemies=not args.no_enemies,
        enable_ice=args.ice,
        boxes_to_meshes=args.boxes_to_meshes,
        enable_gravity=args.gravity,
        strip_checkpoints=args.strip_checkpoints,
        kill_clones=args.kill_clones,
        min_platform_size=args.min_platform_size,
    )

    if args.ladder is not None:
        levels = [float(x.strip()) for x in args.ladder.split(",") if x.strip()]
        if not levels:
            raise SystemExit("--ladder requires at least one numeric value.")
        out_dir = args.out_dir or (ROOT / "runs" / f"{args.input.stem}_ladder")
        manifest: list[dict[str, Any]] = []
        for idx, d in enumerate(levels):
            escalated = escalate_level(level, d, **common)
            out_path = out_dir / f"{args.input.stem}_d{int(round(d * 100)):03d}.json"
            entry: dict[str, Any] = {
                "index": idx,
                "difficulty": round(float(np.clip(d, 0.0, 1.0)), 4),
                "path": str(out_path),
                "stats": escalated["metadata"]["escalation"],
            }
            if not args.dry_run:
                _write_json(out_path, escalated)
                if args.validate:
                    entry["validation"] = validate_with_sim(out_path)
            manifest.append(entry)
            print(f"[{idx}] d={entry['difficulty']:.2f} -> {out_path} | {json.dumps(entry['stats'])}")
        if not args.dry_run:
            _write_json(out_dir / "manifest.json", {"source": str(args.input), "levels": manifest})
        return

    if args.preset is not None:
        d = PRESETS[args.preset]
    elif args.difficulty is not None:
        d = args.difficulty
    else:
        d = PRESETS["hard"]

    escalated = escalate_level(level, d, **common)
    stats = escalated["metadata"]["escalation"]
    if args.dry_run:
        print(json.dumps(stats, indent=2))
        return

    out_path = args.output or (ROOT / "runs" / f"{args.input.stem}_d{int(round(np.clip(d, 0.0, 1.0) * 100)):03d}.json")
    _write_json(out_path, escalated)
    result: dict[str, Any] = {"output": str(out_path), "stats": stats}
    if args.validate:
        result["validation"] = validate_with_sim(out_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
