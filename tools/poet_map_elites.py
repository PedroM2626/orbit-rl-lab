"""POET-inspired mutation + solvability loop with a MAP-Elites archive.

Evolves a diverse archive of **verified solvable** 3D obstacle courses by:
  1. Sampling either a fresh procedural gravity course (tools/gravity_courses.py) or a
     mutated variant of an existing elite (tools/escalate_difficulty.py).
  2. Running a real parallelized Beam Search over Rust BatchEnv snapshots to attempt
     completion, then verifying the discovered action sequence via a clean replay
     from reset(seed=0).
  3. Rejecting candidates that cannot be solved within the search budget.
  4. Inserting replay-verified (level, action_sequence) pairs into a 2D MAP-Elites
     grid indexed by (difficulty_bin, complexity_bin).

Examples:
    python tools/poet_map_elites.py --seed-level levels/tutorial.json --iterations 8 --beam 8 --out-dir runs/poet_tutorial
    python tools/poet_map_elites.py --source gravity --iterations 10 --beam 12 --horizon 18 --out-dir runs/poet_gravity

Academic note:
    A "rejected" candidate means *not solved within the fixed search budget* (a lower
    bound on solvability, not a proof of impossibility). Conversely, every "accepted"
    entry IS replay-verified from reset(seed=0) in the Rust simulator.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "python"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from escalate_difficulty import escalate_level
from gravity_courses import generate_gravity_course
from mario_rl import BatchEnv

GOAL_KINDS = frozenset({"star", "grand_star", "finish"})


def _level_targets(level: dict[str, Any]) -> tuple[list[tuple[str, np.ndarray]], dict[str, int], np.ndarray]:
    """Ordered (id, position) waypoints, id->index lookup, and final goal star position."""
    waypoints = [
        (str(w.get("id", f"wp_{i}")), np.asarray(w["position"], dtype=float))
        for i, w in enumerate(level.get("waypoints", []))
        if isinstance(w, dict) and w.get("position")
    ]
    wp_index = {wid: i for i, (wid, _) in enumerate(waypoints)}
    star_pos = np.array([20.0, 1.0, 0.0], dtype=float)
    for item in level.get("collectibles", []):
        if isinstance(item, dict) and item.get("kind") in GOAL_KINDS and item.get("position"):
            star_pos = np.asarray(item["position"], dtype=float)
            break
    return waypoints, wp_index, star_pos


def _macro_actions(to_target_xz: np.ndarray, include_spin: bool = True) -> list[np.ndarray]:
    """Build a compact set of 5D macro-actions oriented toward ``to_target_xz``."""
    dx, dz = float(to_target_xz[0]), float(to_target_xz[1])
    norm = math.hypot(dx, dz)
    if norm < 1e-4:
        fx, fz = 1.0, 0.0
    else:
        fx, fz = dx / norm, dz / norm
    rx, rz = -fz, fx  # right-hand perpendicular in XZ

    actions: list[np.ndarray] = [
        np.array([fx, fz, 0.0, 0.0, 0.0], dtype=np.float32),               # run straight
        np.array([fx, fz, 1.0, 0.0, 0.0], dtype=np.float32),               # jump forward
        np.array([fx, fz, 1.0, 1.0, 0.0], dtype=np.float32),               # long/crouch jump
        np.array([fx * 0.75 + rx * 0.65, fz * 0.75 + rz * 0.65, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([fx * 0.75 - rx * 0.65, fz * 0.75 - rz * 0.65, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([fx * 0.75 + rx * 0.65, fz * 0.75 + rz * 0.65, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([fx * 0.75 - rx * 0.65, fz * 0.75 - rz * 0.65, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),               # wait (for movers)
    ]
    if include_spin:
        actions.append(np.array([fx, fz, 1.0, 0.0, 1.0], dtype=np.float32))  # jump + spin
        actions.append(np.array([fx, fz, 0.0, 0.0, 1.0], dtype=np.float32))  # run + spin
    return actions


def _current_target(
    state: dict[str, Any],
    waypoints: list[tuple[str, np.ndarray]],
    wp_index: dict[str, int],
    star_pos: np.ndarray,
) -> np.ndarray:
    nxt = state.get("next_waypoint")
    if isinstance(nxt, str) and nxt in wp_index:
        return waypoints[wp_index[nxt]][1]
    if isinstance(nxt, int) and 0 <= nxt < len(waypoints):
        return waypoints[nxt][1]
    return star_pos


def _waypoints_done(state: dict[str, Any], wp_index: dict[str, int]) -> int:
    wps = state.get("waypoints")
    if isinstance(wps, (list, tuple)):
        return len(wps)
    nxt = state.get("next_waypoint")
    if isinstance(nxt, str) and nxt in wp_index:
        return wp_index[nxt]
    if isinstance(nxt, int):
        return nxt
    return 0


def _score_state(
    state: dict[str, Any],
    waypoints: list[tuple[str, np.ndarray]],
    wp_index: dict[str, int],
    star_pos: np.ndarray,
) -> float:
    if state.get("success"):
        return 1_000_000.0 - float(state.get("steps", 0))
    pos = np.asarray(state.get("position", [0.0, 0.0, 0.0]), dtype=float)
    target = _current_target(state, waypoints, wp_index, star_pos)
    dist = float(np.linalg.norm(pos - target))
    wp_done = float(_waypoints_done(state, wp_index)) if waypoints else 0.0
    coins = float(state.get("coins", 0))
    kills = float(state.get("enemy_kills", 0))
    deaths = float(state.get("deaths", 0))
    grounded_bonus = 1.5 if state.get("grounded") else 0.0
    return wp_done * 50.0 - dist + grounded_bonus + 0.5 * coins + 1.5 * kills - 25.0 * deaths


def replay_verify(level_path: Path, macro_seq: list[list[float]], macro_steps: int, seed: int = 0) -> dict[str, Any]:
    """Verify a discovered macro-action sequence from a clean reset(seed)."""
    with BatchEnv(str(level_path), num_envs=1) as env:
        env.reset(seed=seed)
        last_state: dict[str, Any] = {}
        for act in macro_seq:
            a = np.asarray(act, dtype=np.float32).reshape(1, 5)
            hold = a.copy()
            hold[0, 2] = 0.0  # release jump after rising edge on tick 0
            for t in range(macro_steps):
                env.step(a if t == 0 else hold)
                last_state = env.state(0)
                if last_state.get("success") or (last_state.get("terminated") and not last_state.get("success")) or last_state.get("truncated"):
                    return {
                        "verified": bool(last_state.get("success")),
                        "steps": int(last_state.get("steps", 0)),
                        "deaths": int(last_state.get("deaths", 0)),
                        "coins": int(last_state.get("coins", 0)),
                        "health": int(last_state.get("health", 0)),
                    }
        return {
            "verified": bool(last_state.get("success")),
            "steps": int(last_state.get("steps", 0)),
            "deaths": int(last_state.get("deaths", 0)),
            "coins": int(last_state.get("coins", 0)),
            "health": int(last_state.get("health", 0)),
        }


def _restore_batch(env: BatchEnv, restore_map: dict[int, Any], batch_size: int) -> None:
    """Restore `{slot: snapshot}` using `restore_many` if exported, else masked `restore`."""
    if hasattr(env._lib, "mrl_restore_many"):
        env.restore_many(restore_map)
        return
    by_snap: dict[int, tuple[Any, list[int]]] = {}
    for slot, snap in restore_map.items():
        key = id(snap)
        if key not in by_snap:
            by_snap[key] = (snap, [])
        by_snap[key][1].append(slot)
    for snap, slots in by_snap.values():
        mask = np.zeros(batch_size, dtype=bool)
        mask[slots] = True
        env.restore(snap, mask=mask)


def solve_level_beam(
    level: dict[str, Any],
    level_path: Path,
    *,
    beam_width: int = 8,
    horizon: int = 20,
    macro_steps: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Parallelized Beam Search over Rust BatchEnv snapshots.

    Returns dict with ``solved``, ``replay_verified``, ``steps``, ``best_score``,
    ``deaths``, ``coins``, and ``actions`` (if solved).
    """
    waypoints, wp_index, star_pos = _level_targets(level)
    include_spin = level.get("physics_profile") == "galaxy"
    sample_actions = _macro_actions(np.array([1.0, 0.0]), include_spin=include_spin)
    n_actions = len(sample_actions)
    batch_size = max(1, beam_width * n_actions)

    best_score = -1e9
    best_progress = {"waypoints": 0, "dist_to_star": float("inf")}

    with BatchEnv(str(level_path), num_envs=batch_size) as env:
        env.reset(seed=seed)
        init_state = env.state(0)
        init_snap = env.snapshot(0)
        init_score = _score_state(init_state, waypoints, wp_index, star_pos)
        best_score = max(best_score, init_score)
        beam: list[tuple[float, Any, dict[str, Any], list[list[float]]]] = [
            (init_score, init_snap, init_state, [])
        ]

        for _depth in range(horizon):
            restore_map: dict[int, Any] = {}
            planned_actions: list[np.ndarray] = []
            parent_paths: list[list[list[float]]] = []

            slot = 0
            for _, snap, st, path in beam:
                pos = np.asarray(st.get("position", [0.0, 0.0, 0.0]), dtype=float)
                target = _current_target(st, waypoints, wp_index, star_pos)
                dir_xz = np.array([target[0] - pos[0], target[2] - pos[2]], dtype=float)
                for act in _macro_actions(dir_xz, include_spin=include_spin):
                    if slot >= batch_size:
                        break
                    restore_map[slot] = snap
                    planned_actions.append(act)
                    parent_paths.append(path)
                    slot += 1

            if slot == 0:
                break

            _restore_batch(env, restore_map, batch_size)
            act_arr = np.zeros((batch_size, 5), dtype=np.float32)
            for idx, a in enumerate(planned_actions):
                act_arr[idx] = a
            hold_arr = act_arr.copy()
            hold_arr[:, 2] = 0.0  # rising edge jump on tick 0

            finished = [False] * slot
            winner_idx: int | None = None
            winner_path: list[list[float]] | None = None

            for t in range(macro_steps):
                env.step(act_arr if t == 0 else hold_arr)
                for idx in range(slot):
                    if finished[idx]:
                        continue
                    st = env.state(idx)
                    if st.get("success"):
                        winner_idx = idx
                        winner_path = parent_paths[idx] + [planned_actions[idx].tolist()]
                        break
                    if st.get("terminated") or st.get("truncated"):
                        finished[idx] = True
                if winner_idx is not None:
                    break

            if winner_idx is not None and winner_path is not None:
                ver = replay_verify(level_path, winner_path, macro_steps, seed=seed)
                return {
                    "solved": True,
                    "replay_verified": bool(ver["verified"]),
                    "steps": int(ver["steps"]),
                    "deaths": int(ver["deaths"]),
                    "coins": int(ver["coins"]),
                    "health": int(ver["health"]),
                    "best_score": 1_000_000.0 - float(ver["steps"]),
                    "macro_steps": macro_steps,
                    "actions": winner_path,
                }

            candidates: list[tuple[float, Any, dict[str, Any], list[list[float]]]] = []
            for idx in range(slot):
                if finished[idx]:
                    continue
                st = env.state(idx)
                sc = _score_state(st, waypoints, wp_index, star_pos)
                if sc > best_score:
                    best_score = sc
                    pos = np.asarray(st.get("position", [0.0, 0.0, 0.0]), dtype=float)
                    best_progress = {
                        "waypoints": _waypoints_done(st, wp_index),
                        "dist_to_star": round(float(np.linalg.norm(pos - star_pos)), 3),
                    }
                candidates.append((sc, None, st, parent_paths[idx] + [planned_actions[idx].tolist()]))

            if not candidates:
                break

            # Keep diverse top states by score + coarse spatial quantization
            candidates.sort(key=lambda item: item[0], reverse=True)
            chosen_indices: list[int] = []
            # Map sorted candidate back to slot index
            slot_scores = []
            for idx in range(slot):
                if finished[idx]:
                    continue
                st = env.state(idx)
                sc = _score_state(st, waypoints, wp_index, star_pos)
                slot_scores.append((sc, idx, st, parent_paths[idx] + [planned_actions[idx].tolist()]))
            slot_scores.sort(key=lambda item: item[0], reverse=True)

            seen_buckets: set[tuple[int, int, int, int]] = set()
            next_beam: list[tuple[float, Any, dict[str, Any], list[list[float]]]] = []
            grounded_quota = max(2, beam_width // 3)

            # First pass: reserve grounded states so safe platform-wait branches survive.
            for sc, idx, st, path in slot_scores:
                if not st.get("grounded"):
                    continue
                pos = st.get("position", [0.0, 0.0, 0.0])
                bucket = (int(round(pos[0] / 1.5)), int(round(pos[1] / 1.5)), int(round(pos[2] / 1.5)), 1)
                if bucket in seen_buckets:
                    continue
                seen_buckets.add(bucket)
                next_beam.append((sc, env.snapshot(idx), st, path))
                chosen_indices.append(idx)
                if len(next_beam) >= grounded_quota:
                    break

            # Second pass: fill remaining beam slots with best diverse states overall.
            for sc, idx, st, path in slot_scores:
                if len(next_beam) >= beam_width:
                    break
                if idx in chosen_indices:
                    continue
                pos = st.get("position", [0.0, 0.0, 0.0])
                g_flag = 1 if st.get("grounded") else 0
                bucket = (int(round(pos[0] / 1.5)), int(round(pos[1] / 1.5)), int(round(pos[2] / 1.5)), g_flag)
                if bucket in seen_buckets and len(slot_scores) > beam_width:
                    continue
                seen_buckets.add(bucket)
                next_beam.append((sc, env.snapshot(idx), st, path))
                chosen_indices.append(idx)
            # Fill remaining slots if deduplication left room
            if len(next_beam) < beam_width:
                used = set(chosen_indices)
                for sc, idx, st, path in slot_scores:
                    if idx in used:
                        continue
                    next_beam.append((sc, env.snapshot(idx), st, path))
                    if len(next_beam) >= beam_width:
                        break
            beam = next_beam

    return {
        "solved": False,
        "replay_verified": False,
        "steps": 0,
        "deaths": 0,
        "coins": 0,
        "health": 0,
        "best_score": round(float(best_score), 4),
        "best_progress": best_progress,
        "macro_steps": macro_steps,
        "actions": None,
    }


def compute_descriptor(level: dict[str, Any], difficulty: float, bins: int = 5) -> tuple[tuple[int, int], dict[str, Any]]:
    """Compute the 2D MAP-Elites descriptor: (difficulty_bin, complexity_bin)."""
    n_grav = len(level.get("gravity_fields", []))
    n_mov = sum(1 for p in level.get("platforms", []) if p.get("motion"))
    n_mov += sum(1 for m in level.get("meshes", []) if m.get("motion"))
    n_enemies = len(level.get("enemies", []))
    n_haz = len(level.get("hazards", []))
    n_clones = len(level.get("clones", []))
    raw_complexity = n_grav + n_mov + n_enemies + n_haz + n_clones
    norm_complexity = min(1.0, raw_complexity / 18.0)

    d_bin = min(bins - 1, max(0, int(float(np.clip(difficulty, 0.0, 0.9999)) * bins)))
    c_bin = min(bins - 1, max(0, int(float(np.clip(norm_complexity, 0.0, 0.9999)) * bins)))
    metrics = {
        "difficulty": round(float(difficulty), 4),
        "complexity_raw": int(raw_complexity),
        "complexity_norm": round(float(norm_complexity), 4),
        "gravity_fields": n_grav,
        "moving_platforms": n_mov,
        "enemies": n_enemies,
        "hazards": n_haz,
        "clones": n_clones,
    }
    return (d_bin, c_bin), metrics


def compute_fitness(result: dict[str, Any], metrics: dict[str, Any]) -> float:
    """Fitness among verified solvable levels in the same MAP-Elites cell."""
    return (
        100.0 * metrics["difficulty"]
        + 1.5 * metrics["complexity_raw"]
        - 10.0 * float(result.get("deaths", 0))
        + 0.25 * float(result.get("coins", 0))
        - 0.005 * float(result.get("steps", 0))
    )


def solve_level_measured(level: dict[str, Any], level_path: Path, *, seconds: float, seed: int = 0) -> dict[str, Any]:
    """Solve with tools/course_difficulty.py, whose measured difficulty then files the course."""
    from course_difficulty import measure, unsupported

    reason = unsupported(level)
    report = {"status": "not_measured", "reason": reason} if reason else measure(level, level_path, seconds=seconds, seed=seed)
    actions = report.pop("_actions", None)
    solved = report["status"] == "completed"
    verified = replay_verify(level_path, actions.tolist(), 1, seed=0) if solved else {}
    return {
        "solved": solved,
        "replay_verified": bool(verified.get("verified")),
        **{key: int(verified.get(key, 0)) for key in ("steps", "deaths", "coins", "health")},
        "best_score": 1_000_000.0 - verified["steps"] if solved else -1e9,
        "macro_steps": 1,
        "actions": actions.tolist() if solved else None,
        "difficulty": report.get("difficulty"),
        "measure": {k: report[k] for k in ("status", "reason", "difficulty", "standard_error", "route_difficulties", "covered") if k in report},
    }


def run_poet_loop(
    *,
    source: str,
    seed_level_path: Path | None,
    iterations: int,
    out_dir: Path,
    beam_width: int = 8,
    horizon: int = 20,
    macro_steps: int = 10,
    bins: int = 5,
    segments: int = 3,
    seed: int = 0,
    measure_seconds: float = 0.0,
) -> dict[str, Any]:
    """Run the POET-style mutation + solvability + MAP-Elites archiving loop.

    With `measure_seconds`, each candidate gets that search budget from tools/course_difficulty.py and the
    archive files it by its measured difficulty. With 0, the beam search runs and the requested one is used.
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    base_level: dict[str, Any] | None = None
    if seed_level_path is not None:
        base_level = json.loads(seed_level_path.read_text(encoding="utf-8"))

    archive: dict[str, dict[str, Any]] = {}
    elite_levels: list[tuple[dict[str, Any], float]] = []
    history: list[dict[str, Any]] = []
    accepted = 0
    rejected = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "candidate.json"

        for it in range(iterations):
            cand_seed = int(seed * 10_000 + it + 1)

            if source == "gravity" and (not elite_levels or rng.random() < 0.55):
                d = float(rng.uniform(0.05, 0.75))
                cand = generate_gravity_course(
                    seed=cand_seed,
                    difficulty=d,
                    segments=segments,
                    with_checkpoints=True,
                )
                origin = "gravity_fresh"
            elif elite_levels:
                parent_lvl, parent_d = elite_levels[int(rng.integers(len(elite_levels)))]
                delta = float(rng.uniform(0.05, 0.25))
                d = float(np.clip(parent_d + delta, 0.0, 1.0))
                cand = escalate_level(
                    parent_lvl,
                    d,
                    seed=cand_seed,
                    enable_ice=bool(rng.random() < 0.25),
                    enable_gravity=bool(rng.random() < 0.30),
                )
                origin = "elite_mutation"
            else:
                assert base_level is not None, "--seed-level is required for source=escalate"
                d = float(rng.uniform(0.0, 0.75)) if it > 0 else 0.0
                cand = escalate_level(base_level, d, seed=cand_seed)
                origin = "seed_mutation"

            tmp_path.write_text(json.dumps(cand), encoding="utf-8")
            if measure_seconds > 0:
                result = solve_level_measured(cand, tmp_path, seconds=measure_seconds)
            else:
                result = solve_level_beam(
                    cand,
                    tmp_path,
                    beam_width=beam_width,
                    horizon=horizon,
                    macro_steps=macro_steps,
                    seed=0,
                )

            filed = d if result.get("difficulty") is None else result["difficulty"]
            cell_key_tuple, metrics = compute_descriptor(cand, filed, bins=bins)
            metrics["requested_difficulty"] = round(float(d), 4)
            cell_key = f"d{cell_key_tuple[0]}_c{cell_key_tuple[1]}"

            record: dict[str, Any] = {
                "iteration": it,
                "origin": origin,
                "candidate_id": cand.get("id"),
                "cell": cell_key,
                "metrics": metrics,
                "solved": bool(result["solved"]),
                "replay_verified": bool(result["replay_verified"]),
                "steps": result["steps"],
                "best_score": result["best_score"],
                **({"measure": result["measure"]} if "measure" in result else {}),
            }

            if result["solved"] and result["replay_verified"]:
                accepted += 1
                fit = compute_fitness(result, metrics)
                record["fitness"] = round(fit, 4)
                prev = archive.get(cell_key)
                if prev is None or fit > prev["fitness"]:
                    cell_folder = cells_dir / cell_key
                    cell_folder.mkdir(parents=True, exist_ok=True)
                    lvl_path = cell_folder / "level.json"
                    rep_path = cell_folder / "replay.json"
                    lvl_path.write_text(json.dumps(cand, indent=2), encoding="utf-8")
                    rep_path.write_text(
                        json.dumps({
                            "level_id": cand.get("id"),
                            "macro_steps": result["macro_steps"],
                            "steps": result["steps"],
                            "deaths": result["deaths"],
                            "coins": result["coins"],
                            "health": result["health"],
                            "verified": True,
                            "actions": result["actions"],
                        }, indent=2),
                        encoding="utf-8",
                    )
                    archive[cell_key] = {
                        "cell": cell_key,
                        "level_id": cand.get("id"),
                        "level_path": str(lvl_path),
                        "replay_path": str(rep_path),
                        "fitness": round(fit, 4),
                        "steps": result["steps"],
                        "deaths": result["deaths"],
                        "coins": result["coins"],
                        "origin": origin,
                        "metrics": metrics,
                    }
                    elite_levels.append((cand, d))
                    record["archive_action"] = "inserted" if prev is None else "replaced"
                else:
                    record["archive_action"] = "dominated"
            else:
                rejected += 1
                record["archive_action"] = "rejected_unsolvable"

            history.append(record)
            print(
                f"[it {it:02d}] {origin:14s} d={d:.2f} cell={cell_key} "
                f"solved={result['solved']} verified={result['replay_verified']} "
                f"action={record['archive_action']} steps={result['steps']} best={result['best_score']:.1f}",
                flush=True,
            )

    total_cells = bins * bins
    coverage = len(archive) / float(total_cells)
    qd_score = sum(entry["fitness"] for entry in archive.values())
    summary: dict[str, Any] = {
        "tool": "tools/poet_map_elites.py",
        "source": source,
        "seed": seed,
        "iterations": iterations,
        "beam_width": beam_width,
        "horizon": horizon,
        "macro_steps": macro_steps,
        "bins": bins,
        "measure_seconds": measure_seconds,
        "total_cells": total_cells,
        "filled_cells": len(archive),
        "coverage": round(coverage, 4),
        "qd_score": round(qd_score, 4),
        "accepted": accepted,
        "rejected_unsolvable": rejected,
        "archive": archive,
        "history": history,
    }
    (out_dir / "archive.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("escalate", "gravity"), default="escalate")
    parser.add_argument("--seed-level", type=Path, default=None, help="Base level JSON (required for --source escalate).")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--macro-steps", type=int, default=10)
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--segments", type=int, default=3, help="Segments per generated gravity course.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--measure-seconds", type=float, default=15.0,
                        help="Search budget per candidate; files it by measured difficulty. 0 keeps the beam search and the requested one.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "poet_archive")
    args = parser.parse_args()

    if args.source == "escalate" and args.seed_level is None:
        parser.error("--seed-level is required when --source escalate")

    summary = run_poet_loop(
        source=args.source,
        seed_level_path=args.seed_level,
        iterations=args.iterations,
        out_dir=args.out_dir,
        beam_width=args.beam,
        horizon=args.horizon,
        macro_steps=args.macro_steps,
        bins=args.bins,
        segments=args.segments,
        seed=args.seed,
        measure_seconds=args.measure_seconds,
    )
    print(
        f"Archive complete: {summary['filled_cells']}/{summary['total_cells']} cells "
        f"(coverage={summary['coverage']:.2%}, accepted={summary['accepted']}, "
        f"rejected={summary['rejected_unsolvable']}, qd_score={summary['qd_score']:.2f})"
    )


if __name__ == "__main__":
    main()
