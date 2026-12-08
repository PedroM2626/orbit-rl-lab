"""Two-Phase Go-Explore solver (Ecoffet et al., Nature 2021) + cross-game transfer evaluation.

Phase 1 (Archive Discovery — Track B, zero human waypoints / zero demonstrations):
  Runs PPO + Go-Explore (`go_explore_plus_dist3d_plus_novelty`, `go_explore_archive`)
  with frontier eviction until the agent discovers a verified `full_start -> star`
  trajectory purely through self-exploration.

Phase 2 (Policy-from-Archive Robustification -> Closed-Loop `full_start` Neural Policy):
  Replays the agent's OWN discovered trajectory to collect `(obs_t, act_t)` pairs and
  a self-discovered `PolylineRoute` (still zero human waypoints), warm-starts a fresh
  `PolicyAgent` via Self-Imitation Behavioral Cloning on its own trajectory, and
  robustifies with closed-loop PPO + Self-Imitation under frozen `full_start` evaluation.

Optional Transfer Evaluation:
  Evaluates the trained closed-loop `best.pt` policy on a target level/variant (e.g.,
  TTC N64 -> TTC DS with N64 controller on DS geometry AND native DS Mario controller).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv
from mario_rl.benchmark_suite import (
    BenchmarkConfig,
    BenchmarkTask,
    InvariantRewardContract,
    PolylineRoute,
    build_reference_route_and_anchors,
    erase_loops,
    evaluate_policy_full_start,
    native_vector_observation,
    resample_polyline,
)
from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
from mario_rl.rl_task import action_table


def _verify_and_collect_discovered(
    level_path: Path,
    variant: str,
    root_seed: int,
    actions: np.ndarray,
    config: BenchmarkConfig,
) -> dict:
    """Replay the agent's own discovered action sequence from canonical full_start."""
    table = action_table(config.action_preset)
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    raw_pts: list[np.ndarray] = []
    succeeded = False
    with BatchEnv(level_path, variant=variant, num_envs=1, seed=root_seed) as env:
        env.reset_done(np.array([True]), seed=root_seed)
        raw_pts.append(env.observations[0, :3].astype(np.float64) * 50.0)
        for a in actions:
            o = native_vector_observation(env, config.obs_mode, sensor_range=config.sensor_range)[0]
            obs_list.append(o.copy())
            act_list.append(int(a))
            _, _, term, trunc, _ = env.step(table[np.array([int(a)], dtype=np.int64)])
            raw_pts.append(env.observations[0, :3].astype(np.float64) * 50.0)
            if term[0] or trunc[0]:
                succeeded = bool(env.state(0)["success"])
                break
    return {
        "verified_success": succeeded,
        "steps": len(act_list),
        "obs": np.asarray(obs_list, dtype=np.float32),
        "actions": np.asarray(act_list, dtype=np.int64),
        "positions": np.asarray(raw_pts, dtype=np.float64),
    }


def _evolutionary_frontier_climb(
    task: BenchmarkTask,
    rng: np.random.Generator,
    num_actions: int,
    *,
    vertical_priority: bool = True,
    horizon: int = 240,
    macro_len: int = 6,
    generations: int = 12,
    refresh_every: int = 3,
) -> bool:
    """Chained evolutionary beam search (GA/CEM) from top-16 diverse frontier snapshots.

    100% pure Track-B (optimizes altitude `y`, horizontal exploration displacement from the
    frontier ledge, and `dist3d` to `goal_pos`, zero human route). Refreshes frontier elites
    every `refresh_every` generations so newly discovered higher ledges are immediately climbed.
    """
    if not task.archive:
        return False
    c = task.config
    n = c.num_envs
    n_macros = max(1, horizon // macro_len)
    jump_actions = np.flatnonzero((task.table[:, 2] > 0.5) | (task.table[:, 4] > 0.5))
    if len(jump_actions) == 0:
        jump_actions = np.arange(num_actions)

    def _pick_elites_and_init():
        keys = list(task.archive.keys())
        entries = [task.archive[k] for k in keys]
        dists = np.array([e["dist"] for e in entries], dtype=np.float64)
        ys = np.array([e.get("y", -999.0) for e in entries], dtype=np.float64)
        chosen = np.array([e["chosen"] for e in entries], dtype=np.float64)
        if vertical_priority:
            band = np.flatnonzero(ys >= float(ys.max()) - 18.0)
            if len(band) == 0:
                band = np.arange(len(entries))
            order = np.argsort(chosen[band])
            elites_idx = band[order[: min(16, len(order))]]
        else:
            k_top = min(32, len(entries))
            cand = np.argpartition(dists, k_top - 1)[:k_top]
            order = np.argsort(chosen[cand])
            elites_idx = cand[order[: min(16, len(order))]]
        ek = [keys[int(idx)] for idx in elites_idx]
        for k in ek:
            task.archive[k]["chosen"] += 1
        p_of = np.arange(n) % len(ek)
        ch = rng.integers(0, num_actions, size=(n, n_macros), dtype=np.int64)
        u0 = rng.random((n, n_macros))
        ch = np.where(u0 < 0.15, 0, np.where(u0 < 0.65, rng.choice(jump_actions, size=(n, n_macros)), ch))
        return ek, p_of, ch

    elite_keys, parent_of, chroms = _pick_elites_and_init()

    def _restore_parents():
        fallback = max(task.archive.values(), key=lambda e: e.get("y", -999.0))
        start_pos = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            entry = task.archive.get(elite_keys[int(parent_of[i])]) or fallback
            mask = np.arange(n) == i
            task.env.restore(entry["snapshot"], mask)
            task.env_anchor_idx[i] = -1
            task.from_archive[i] = True
            task.env_root_seed[i] = int(entry["root_seed"])
            task.env_prefix_actions[i] = entry["actions"]
            task.env_seg_actions[i] = []
            pos = task.env.observations[i, :3].astype(np.float64) * 50.0
            start_pos[i] = pos
            d0 = float(np.linalg.norm(pos - task.goal))
            task.prev_dist[i] = d0
            task.best_dist[i] = d0
            s0 = task.route.locate(pos)
            task.route_best_s[i] = s0 if s0 is not None else 0.0
            task.route_last_s[i] = task.route_best_s[i]
            task.prev_health[i] = float(task.env.observations[i, 13])
            task.lengths[i] = 0
            task.idle_steps[i] = 0
            task.ep_returns[i] = 0.0
            task.ep_goal_r[i] = 0.0
            task.ep_damage_r[i] = 0.0
            task.ep_route_r[i] = 0.0
            task.ep_explore_r[i] = 0.0
            task.ep_damage_count[i] = 0
            task.ep_novelty_paid[i] = 0.0
            task.voxel_visits[i].clear()
        task.observation = task._vector_obs()
        return start_pos

    for gen in range(generations):
        if gen > 0 and gen % refresh_every == 0:
            elite_keys, parent_of, chroms = _pick_elites_and_init()
        start_pos = _restore_parents()
        best_y_ep = np.full(n, -9999.0, dtype=np.float64)
        best_d_ep = np.full(n, 9999.0, dtype=np.float64)
        max_hdisp = np.zeros(n, dtype=np.float64)
        alive_ep = np.ones(n, dtype=bool)
        for m_i in range(n_macros):
            act_vec = chroms[:, m_i]
            for sub in range(macro_len):
                _, _, _, term, trunc, _ = task.step(act_vec)
                step_global = m_i * macro_len + sub
                pos = task.env.observations[:, :3].astype(np.float64) * 50.0
                d_now = np.linalg.norm(pos - task.goal, axis=1)
                y_now = pos[:, 1]
                hdisp = np.hypot(pos[:, 0] - start_pos[:, 0], pos[:, 2] - start_pos[:, 2])
                grd = task.env.observations[:, 12] > 0.5
                still_ok = alive_ep & ~(term | trunc)
                eff_y = np.where(grd, y_now, y_now - 1.5)
                best_y_ep = np.where(still_ok, np.maximum(best_y_ep, eff_y), best_y_ep)
                best_d_ep = np.where(still_ok, np.minimum(best_d_ep, d_now), best_d_ep)
                # Reward horizontal traversal only while staying near or above starting altitude
                high_ok = still_ok & (y_now >= start_pos[:, 1] - 2.0)
                max_hdisp = np.where(high_ok, np.maximum(max_hdisp, hdisp), max_hdisp)
                if step_global % 3 == 0:
                    for idx in np.flatnonzero(still_ok):
                        task._offer_archive(int(idx), pos[idx], float(d_now[idx]))
                alive_ep &= ~(term | trunc)
                if task.discovered_solution is not None:
                    return True
                if not alive_ep.any():
                    break
            if not alive_ep.any():
                break

        if vertical_priority:
            fitness = best_y_ep * 2.5 + 0.35 * max_hdisp - 0.10 * best_d_ep
        else:
            fitness = -best_d_ep + 0.15 * best_y_ep
        top_k = min(24, n)
        elite_ids = np.argpartition(-fitness, top_k - 1)[:top_k]
        elite_ids = elite_ids[np.argsort(-fitness[elite_ids])]

        next_chroms = np.empty_like(chroms)
        next_parents = np.empty_like(parent_of)
        keep = min(16, top_k)
        next_chroms[:keep] = chroms[elite_ids[:keep]]
        next_parents[:keep] = parent_of[elite_ids[:keep]]
        for i in range(keep, n):
            src = int(elite_ids[int(rng.integers(0, top_k))])
            child = chroms[src].copy()
            n_mut = int(rng.integers(1, max(2, n_macros // 4)))
            mut_pos = rng.choice(n_macros, size=n_mut, replace=False)
            for mp in mut_pos:
                u = rng.random()
                if u < 0.15:
                    child[mp] = 0
                elif u < 0.65:
                    child[mp] = int(rng.choice(jump_actions))
                else:
                    child[mp] = int(rng.integers(0, num_actions))
            next_chroms[i] = child
            next_parents[i] = parent_of[src]
        chroms = next_chroms
        parent_of = next_parents
    return False


def _frontier_burst(
    task: BenchmarkTask,
    rng: np.random.Generator,
    num_actions: int,
    burst_steps: int = 180,
    rounds: int = 6,
    *,
    vertical_priority: bool = False,
) -> bool:
    """Focused 256-env evolutionary frontier beam from the top-16/32 closest/highest archive cells.

    Each round starts from the current best frontier snapshots, explores varied initial wait
    delays (for moving platforms/clock hands) and acrobatic `platformer54` holds (`k in [2, 8]`),
    snapshots progress every 3 steps, AND chains the next round from newly discovered higher/closer
    frontier cells (multi-generation vertical/goal climbing with zero human waypoints).
    Returns True if `task.discovered_solution` is found during the burst.
    """
    if not task.archive:
        return False
    c = task.config
    n = c.num_envs
    # Identify jumping/acrobatic action indices (jump=col2 or crouch+jump or spin)
    jump_actions = np.flatnonzero((task.table[:, 2] > 0.5) | (task.table[:, 4] > 0.5))
    if len(jump_actions) == 0:
        jump_actions = np.arange(num_actions)

    for rd in range(rounds):
        entries = list(task.archive.values())
        dists = np.array([e["dist"] for e in entries], dtype=np.float64)
        ys = np.array([e.get("y", -999.0) for e in entries], dtype=np.float64)
        chosen = np.array([e["chosen"] for e in entries], dtype=np.float64)
        if vertical_priority:
            band = np.flatnonzero(ys >= float(ys.max()) - 18.0)
            if len(band) == 0:
                band = np.arange(len(entries))
            order = np.argsort(chosen[band])
            pool = band[order[: min(16, len(order))]]
        else:
            k_dist = min(8, len(entries))
            k_y = min(8, len(entries))
            top_d = np.argpartition(dists, k_dist - 1)[:k_dist]
            top_y = np.argpartition(-ys, k_y - 1)[:k_y]
            pool = np.concatenate([top_d, top_d, top_y])
        # Restore all `n` envs to the frontier pool
        for i in range(n):
            entry = entries[int(pool[i % len(pool)])]
            mask = np.arange(n) == i
            task.env.restore(entry["snapshot"], mask)
            entry["chosen"] += 1
            task.env_anchor_idx[i] = -1
            task.from_archive[i] = True
            task.env_root_seed[i] = int(entry["root_seed"])
            task.env_prefix_actions[i] = entry["actions"]
            task.env_seg_actions[i] = []
            pos = task.env.observations[i, :3].astype(np.float64) * 50.0
            d0 = float(np.linalg.norm(pos - task.goal))
            task.prev_dist[i] = d0
            task.best_dist[i] = d0
            s0 = task.route.locate(pos)
            task.route_best_s[i] = s0 if s0 is not None else 0.0
            task.route_last_s[i] = task.route_best_s[i]
            task.prev_health[i] = float(task.env.observations[i, 13])
            task.lengths[i] = 0
            task.idle_steps[i] = 0
            task.ep_returns[i] = 0.0
            task.ep_goal_r[i] = 0.0
            task.ep_damage_r[i] = 0.0
            task.ep_route_r[i] = 0.0
            task.ep_explore_r[i] = 0.0
            task.ep_damage_count[i] = 0
            task.ep_novelty_paid[i] = 0.0
            task.voxel_visits[i].clear()
        task.observation = task._vector_obs()

        # 20% wait 5..45f, 10% wait 45..110f (moving hands/Thwomp), 70% move immediately
        u_w = rng.random(n)
        wait_left = np.where(u_w < 0.20, rng.integers(5, 45, size=n), np.where(u_w < 0.30, rng.integers(45, 110, size=n), 0))
        cur_actions = np.zeros(n, dtype=np.int64)
        hold_left = np.zeros(n, dtype=np.int64)
        for step_i in range(burst_steps):
            waiting = wait_left > 0
            need_new = (~waiting) & (hold_left <= 0)
            if need_new.any():
                m = int(need_new.sum())
                # 65% acrobatic/jump actions, 35% full preset
                use_jump = rng.random(m) < 0.65
                picked = np.where(
                    use_jump,
                    rng.choice(jump_actions, size=m),
                    rng.integers(0, num_actions, size=m),
                )
                cur_actions[need_new] = picked
                hold_left[need_new] = rng.integers(2, 9, size=m)
            actions = np.where(waiting, 0, cur_actions)
            wait_left = np.maximum(0, wait_left - 1)
            hold_left = np.where(waiting, hold_left, hold_left - 1)
            _, _, _, term, trunc, _ = task.step(actions)
            # Finer archive offering every 3 steps during burst
            if step_i % 3 == 0:
                alive = ~(term | trunc)
                pos = task.env.observations[:, :3].astype(np.float64) * 50.0
                d_now = np.linalg.norm(pos - task.goal, axis=1)
                for idx in np.flatnonzero(alive):
                    task._offer_archive(int(idx), pos[idx], float(d_now[idx]))
            if task.discovered_solution is not None:
                return True
    return False


def _save_frontier_archive(task: BenchmarkTask, path: Path, top_k: int = 128) -> int:
    """Save the top-K highest-altitude (or closest-to-goal) archive action chains to JSON."""
    if not task.archive:
        return 0
    entries = list(task.archive.values())
    if task.vertical_tower:
        entries.sort(key=lambda e: (-e.get("y", -999.0), e["dist"]))
    else:
        entries.sort(key=lambda e: (e["dist"], -e.get("y", -999.0)))
    kept = entries[:top_k]
    payload = [
        {
            "root_seed": int(e["root_seed"]),
            "y": float(e.get("y", 0.0)),
            "dist": float(e["dist"]),
            "actions": [int(a) for a in e["actions"]],
        }
        for e in kept
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return len(payload)


def _seed_archive_from_file(task: BenchmarkTask, path: Path) -> int:
    """Replay saved frontier action chains into `task.archive` so Stage 1B resumes at high altitude."""
    if not path.is_file():
        return 0
    items = json.loads(path.read_text(encoding="utf-8-sig"))
    c = task.config
    table = task.table
    loaded = 0
    with BatchEnv(task.level_path, variant=c.variant, num_envs=1, seed=0) as env:
        for item in items:
            rseed = int(item["root_seed"])
            acts = np.asarray(item["actions"], dtype=np.uint8)
            env.reset_done(np.array([True]), seed=rseed)
            ok = True
            for a in acts:
                _, _, term, trunc, _ = env.step(table[np.array([int(a)], dtype=np.int64)])
                if term[0] or trunc[0]:
                    ok = False
                    break
            if not ok:
                continue
            pos = env.observations[0, :3].astype(np.float64) * 50.0
            dist = float(np.linalg.norm(pos - task.goal))
            key = (
                int(np.floor(pos[0] / c.go_explore_cell_m)),
                int(np.floor(pos[1] / c.go_explore_cell_m)),
                int(np.floor(pos[2] / c.go_explore_cell_m)),
                bool(env.observations[0, 12] > 0.5),
            )
            snap = env.snapshot(0)
            old = task.archive.get(key)
            if old is not None:
                old["snapshot"].close()
            task.archive[key] = {
                "snapshot": snap,
                "dist": dist,
                "y": float(pos[1]),
                "hp": float(env.observations[0, 13]),
                "elapsed": float(env.observations[0, 17]),
                "chosen": 0,
                "root_seed": rseed,
                "actions": acts,
            }
            loaded += 1
    return loaded


def run_phase1b_ppo_climb(
    level_path: Path,
    variant: str,
    route: PolylineRoute,
    goal_pos: np.ndarray,
    archive_path: Path,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    num_envs: int = 256,
    max_transitions: int = 12_000_000,
    go_explore_limit: int = 16384,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[dict | None, dict]:
    """Stage 1B: Closed-loop PPO (`obs=lidar`) climbing from saved high-altitude archive with pure `y_ratchet`."""
    cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="go_explore_archive",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=num_envs,
        go_explore_cell_m=2.0,
        go_explore_limit=go_explore_limit,
        go_explore_start_fraction=0.02,
        go_explore_interval=5,
        go_explore_segment_steps=400,
        seed=seed,
    )
    verify_cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="full_start",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=1,
        seed=seed,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
    rng = np.random.default_rng(seed + 1337)
    t0 = time.perf_counter()
    with BenchmarkTask(level_path, cfg, contract, route=route, goal_pos=goal_pos) as task:
        n_loaded = _seed_archive_from_file(task, archive_path)
        for i in range(num_envs):
            task._reset_env_slot(i)
        task.observation = task._vector_obs()
        obs_shape = tuple(task.observation.shape[1:])
        num_actions = len(task.table)
        pcfg = PolicyConfig(
            hidden=256,
            rollout=64,
            epochs=4,
            minibatch=1024 if num_envs >= 256 else 512,
            lr=3e-4,
            gamma=0.997,
            entropy=0.03,
        )
        agent = PolicyAgent(obs_shape, num_actions, pcfg, device=device)
        best_y_ep = task.env.observations[:, 1].astype(np.float64) * 50.0
        init_max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
        print(
            f"[Stage 1B PPO y_ratchet] Seeded {n_loaded} frontier snapshots (max_y={init_max_y:.1f}m) | "
            f"obs={obs_mode} | n={num_envs} | budget={max_transitions:,}",
            flush=True,
        )
        next_log = 500_000
        while task.transitions < max_transitions:
            actions = agent.act(task.observation, deterministic=False)
            s, r_base, ns, term, trunc, _ = task.step(actions)
            # Replace horizontal dist3d shaping with pure grounded altitude `y_ratchet` (+ goal/damage/novelty)
            # Zero human waypoints: uses only Mario's vertical coordinate `y` and grounded flag!
            y_now = task.env.observations[:, 1].astype(np.float64) * 50.0
            grd = task.env.observations[:, 12] > 0.5
            alive = ~(term | trunc)
            y_gain = np.where(alive & grd & (y_now > best_y_ep), y_now - best_y_ep, 0.0)
            best_y_ep = np.where(alive & grd, np.maximum(best_y_ep, y_now), best_y_ep)
            # Keep goal (+50) / damage from r_base, add altitude ratchet
            r_y = (0.5 * y_gain + np.clip(r_base, -2.0, 50.0) * 0.15 + np.where(r_base > 25.0, 50.0, 0.0)).astype(np.float32)
            done = term | trunc
            if done.any():
                best_y_ep[done] = task.env.observations[done, 1].astype(np.float64) * 50.0
            agent.observe(s, actions, r_y, ns, term, trunc)
            agent.update(rng)
            if task.discovered_solution is not None:
                sol = task.discovered_solution
                ver = _verify_and_collect_discovered(
                    level_path, variant, sol["root_seed"], sol["actions"], verify_cfg
                )
                if ver["verified_success"]:
                    dt = time.perf_counter() - t0
                    print(
                        f"[Stage 1B PPO] STAR DISCOVERED & VERIFIED at {task.transitions:,} trans ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                        f"steps={ver['steps']} | cells={len(task.archive)}",
                        flush=True,
                    )
                    return {**sol, "verified": ver}, {
                        "stage1b_transitions": int(task.transitions),
                        "stage1b_wall_seconds": round(dt, 2),
                        "stage1b_sps": round(task.transitions / max(dt, 1e-6), 1),
                        "archive_cells": int(len(task.archive)),
                        "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                        "max_archive_y_m": float(max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)),
                    }
            if task.transitions >= next_log:
                dt = time.perf_counter() - t0
                best_d = min((e["dist"] for e in task.archive.values()), default=999.0)
                max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
                print(
                    f"[Stage 1B PPO] {task.transitions:,}/{max_transitions:,} ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                    f"cells={len(task.archive)} | route={task.stats['overall_best_route_frac']*100:.1f}% | "
                    f"min_dist={best_d:.1f}m | max_y={max_y:.1f}m | stars={task.stats['assisted_successes']}",
                    flush=True,
                )
                next_log += 500_000
                _save_frontier_archive(task, archive_path, top_k=128)
        dt = time.perf_counter() - t0
        best_d = min((e["dist"] for e in task.archive.values()), default=999.0)
        max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
        _save_frontier_archive(task, archive_path, top_k=128)
        return None, {
            "stage1b_transitions": int(task.transitions),
            "stage1b_wall_seconds": round(dt, 2),
            "stage1b_sps": round(task.transitions / max(dt, 1e-6), 1),
            "archive_cells": int(len(task.archive)),
            "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
            "min_archive_dist_m": float(best_d),
            "max_archive_y_m": float(max_y),
            "assisted_successes": int(task.stats["assisted_successes"]),
        }


def run_phase1_rrt_climb(
    level_path: Path,
    variant: str,
    route: PolylineRoute,
    goal_pos: np.ndarray,
    archive_path: Path | None,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    num_envs: int = 256,
    max_transitions: int = 25_000_000,
    max_cells: int = 40_000,
    segment_steps: int = 40,
    seed: int = 0,
) -> tuple[dict | None, dict]:
    """Short-segment phase-aware RRT Go-Explore (zero human route, zero NN overhead).

    Uses `(x, y, z, grounded, phase_bin)` keys so moving clock hands, treadmills, and
    Thwomps retain distinct timing phases at each 2m voxel, expanding short 40-step
    branches from the least-visited cells in the upper altitude band (`y >= max_y - 12m`).
    """
    cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="go_explore_archive",
        obs_mode="vector",
        action_preset=action_preset,
        variant=variant,
        num_envs=num_envs,
        go_explore_cell_m=2.0,
        go_explore_limit=max_cells,
        go_explore_start_fraction=0.0,
        go_explore_interval=1000000,  # we manage phase-aware archive offers explicitly below
        go_explore_segment_steps=segment_steps,
        seed=seed,
    )
    verify_cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="full_start",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=1,
        seed=seed,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
    rng = np.random.default_rng(seed + 4242)
    t0 = time.perf_counter()

    level_doc = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    level_max_steps = int(level_doc.get("max_steps", 7200))
    for v_doc in level_doc.get("variants", []):
        if v_doc.get("id") == variant and v_doc.get("max_steps"):
            level_max_steps = int(v_doc["max_steps"])
    rrt_step_cap = max(200, level_max_steps - 40)

    with BenchmarkTask(level_path, cfg, contract, route=route, goal_pos=goal_pos) as task:
        num_actions = len(task.table)
        jump_actions = np.flatnonzero((task.table[:, 2] > 0.5) | (task.table[:, 4] > 0.5))
        if len(jump_actions) == 0:
            jump_actions = np.arange(num_actions)

        rrt_archive: dict[tuple, dict] = {}
        large_course = bool((not task.vertical_tower) and task.initial_goal_dist > 200.0)
        rrt_cell_m = 2.5 if large_course else 2.0
        eff_segment_steps = max(segment_steps, 50) if large_course else segment_steps
        offer_every = 10

        def _evict_batch():
            """O(1)-amortized batch eviction: drop the worst 15% of cells in one sweep."""
            drop_n = max(1, int(max_cells * 0.15))
            if task.vertical_tower:
                ordered = sorted(rrt_archive.items(), key=lambda kv: kv[1]["y"])
            elif large_course:
                # Evict heavily-visited cells that are neither near min_dist nor near max_y
                ordered = sorted(rrt_archive.items(), key=lambda kv: (-kv[1]["chosen"], -kv[1]["dist"]))
            else:
                ordered = sorted(rrt_archive.items(), key=lambda kv: -kv[1]["dist"])
            for k, _ in ordered[:drop_n]:
                rrt_archive.pop(k)["snapshot"].close()

        def _offer_rrt(i: int, pos: np.ndarray, dist: float, grd: bool, hp: float, full_acts: np.ndarray, rseed: int):
            # Reject only right at the level's max_steps ceiling so frontier cells retain climb budget
            if len(full_acts) >= rrt_step_cap:
                return
            phase_bin = 0 if large_course else ((len(full_acts) // 25) % 8 if task.vertical_tower else (len(full_acts) // 30) % 4)
            key = (
                int(np.floor(pos[0] / rrt_cell_m)),
                int(np.floor(pos[1] / rrt_cell_m)),
                int(np.floor(pos[2] / rrt_cell_m)),
                bool(grd),
                phase_bin,
            )
            old = rrt_archive.get(key)
            if old is not None:
                if hp < old["hp"] or (hp == old["hp"] and len(full_acts) >= len(old["actions"])):
                    return
                old["snapshot"].close()
            elif len(rrt_archive) >= max_cells:
                _evict_batch()
            rrt_archive[key] = {
                "snapshot": task.env.snapshot(i),
                "dist": float(dist),
                "y": float(pos[1]),
                "hp": float(hp),
                "chosen": 0,
                "root_seed": int(rseed),
                "actions": full_acts,
            }

        # Seed from persistent frontier archive if available, else seed from full_start
        if archive_path is not None and archive_path.is_file():
            items = json.loads(archive_path.read_text(encoding="utf-8-sig"))
            with BatchEnv(level_path, variant=variant, num_envs=1, seed=0) as senv:
                for item in items:
                    rseed = int(item["root_seed"])
                    acts = np.asarray(item["actions"], dtype=np.uint8)
                    senv.reset_done(np.array([True]), seed=rseed)
                    ok = True
                    for a in acts:
                        _, _, term, trunc, _ = senv.step(task.table[np.array([int(a)], dtype=np.int64)])
                        if term[0] or trunc[0]:
                            ok = False
                            break
                    if not ok:
                        continue
                    pos = senv.observations[0, :3].astype(np.float64) * 50.0
                    dist = float(np.linalg.norm(pos - task.goal))
                    phase_bin = (len(acts) // 25) % 8 if task.vertical_tower else (len(acts) // 30) % 4
                    key = (
                        int(np.floor(pos[0] / 2.0)),
                        int(np.floor(pos[1] / 2.0)),
                        int(np.floor(pos[2] / 2.0)),
                        bool(senv.observations[0, 12] > 0.5),
                        phase_bin,
                    )
                    if key in rrt_archive:
                        rrt_archive[key]["snapshot"].close()
                    rrt_archive[key] = {
                        "snapshot": senv.snapshot(0),
                        "dist": dist,
                        "y": float(pos[1]),
                        "hp": float(senv.observations[0, 13]),
                        "chosen": 0,
                        "root_seed": rseed,
                        "actions": acts,
                    }
        else:
            pos0 = task.env.observations[0, :3].astype(np.float64) * 50.0
            _offer_rrt(0, pos0, float(np.linalg.norm(pos0 - task.goal)), True, 1.0, np.empty(0, dtype=np.uint8), int(task.env_root_seed[0]))

        init_max_y = max((e["y"] for e in rrt_archive.values()), default=-999.0)
        init_min_d = min((e["dist"] for e in rrt_archive.values()), default=999.0)
        print(
            f"[Phase 1 RRT] Seeded {len(rrt_archive)} phase-aware cells (max_y={init_max_y:.1f}m, min_dist={init_min_d:.1f}m) | "
            f"seg={segment_steps} | n={num_envs} | vertical={task.vertical_tower}",
            flush=True,
        )

        def _save_rrt(out_p: Path | None, top_k: int = 256):
            if out_p is None or not rrt_archive:
                return
            ent = list(rrt_archive.values())
            if task.vertical_tower:
                ent.sort(key=lambda e: (-e["y"], e["dist"]))
            else:
                ent.sort(key=lambda e: (e["dist"], -e["y"]))
            payload = [
                {
                    "root_seed": int(e["root_seed"]),
                    "y": float(e["y"]),
                    "dist": float(e["dist"]),
                    "actions": [int(a) for a in e["actions"]],
                }
                for e in ent[:top_k]
            ]
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload), encoding="utf-8")

        next_log = 500_000
        save_p = archive_path or (ROOT / "runs" / "rrt_frontier_archive.json")
        try:
            while task.transitions < max_transitions:
                entries = list(rrt_archive.values())
                chosen = np.array([e["chosen"] for e in entries], dtype=np.float64)
                dists = np.array([e["dist"] for e in entries], dtype=np.float64)
                use_dist_finish = float(dists.min()) < 25.0
                if task.vertical_tower and not use_dist_finish:
                    ys = np.array([e["y"] for e in entries], dtype=np.float64)
                    # 85% from upper 10m band, 15% full archive; strong 1/(1+chosen)^2 anti-revisit
                    band = np.flatnonzero(ys >= float(ys.max()) - 10.0)
                    if len(band) == 0:
                        band = np.arange(len(entries))
                    w_band = 1.0 / np.square(1.0 + chosen[band])
                    w_all = 1.0 / np.square(1.0 + chosen)
                    n_band = int(num_envs * 0.85)
                    picked_b = band[rng.choice(len(band), size=n_band, p=w_band / w_band.sum())]
                    picked_a = rng.choice(len(entries), size=num_envs - n_band, p=w_all / w_all.sum())
                    picked = np.concatenate([picked_b, picked_a])
                elif large_course and not use_dist_finish:
                    # Dual-Frontier + Novelty: 40% upper-altitude band (climbs spiral stairs/ramps),
                    # 40% closest-to-goal 3D band (crosses planets), 20% global least-visited novelty.
                    ys = np.array([e["y"] for e in entries], dtype=np.float64)
                    y_band = np.flatnonzero(ys >= float(ys.max()) - 12.0)
                    if len(y_band) == 0:
                        y_band = np.arange(len(entries))
                    d_band = np.flatnonzero(dists <= float(dists.min()) + 25.0)
                    if len(d_band) == 0:
                        d_band = np.arange(len(entries))
                    w_y = 1.0 / np.square(1.0 + chosen[y_band])
                    w_d = 1.0 / np.square(1.0 + chosen[d_band])
                    w_all = 1.0 / np.power(1.0 + chosen, 3.0)
                    n_y = int(num_envs * 0.40)
                    n_d = int(num_envs * 0.40)
                    n_a = num_envs - n_y - n_d
                    picked_y = y_band[rng.choice(len(y_band), size=n_y, p=w_y / w_y.sum())]
                    picked_d = d_band[rng.choice(len(d_band), size=n_d, p=w_d / w_d.sum())]
                    picked_a = rng.choice(len(entries), size=n_a, p=w_all / w_all.sum())
                    picked = np.concatenate([picked_y, picked_d, picked_a])
                else:
                    band_r = 8.0 if use_dist_finish else 25.0
                    band = np.flatnonzero(dists <= float(dists.min()) + band_r)
                    if len(band) == 0:
                        band = np.arange(len(entries))
                    w_band = 1.0 / np.square(1.0 + chosen[band])
                    w_all = 1.0 / np.square(1.0 + chosen)
                    n_band = int(num_envs * 0.85)
                    picked_b = band[rng.choice(len(band), size=n_band, p=w_band / w_band.sum())]
                    picked_a = rng.choice(len(entries), size=num_envs - n_band, p=w_all / w_all.sum())
                    picked = np.concatenate([picked_b, picked_a])

                # Restore all `num_envs` slots for one short RRT wave
                for i in range(num_envs):
                    entry = entries[int(picked[i])]
                    mask = np.arange(num_envs) == i
                    task.env.restore(entry["snapshot"], mask)
                    entry["chosen"] += 1
                    task.env_root_seed[i] = int(entry["root_seed"])
                    task.env_prefix_actions[i] = entry["actions"]
                    task.env_seg_actions[i] = []
                    task.lengths[i] = 0
                    task.idle_steps[i] = 0

                cur_actions = np.zeros(num_envs, dtype=np.int64)
                hold_left = np.zeros(num_envs, dtype=np.int64)
                # 20% of envs wait 5..25 frames (for moving hands/Thwomp)
                wait_left = np.where(rng.random(num_envs) < 0.20, rng.integers(5, 25, size=num_envs), 0)
                alive = np.ones(num_envs, dtype=bool)

                for st_i in range(eff_segment_steps):
                    waiting = wait_left > 0
                    need = (~waiting) & (hold_left <= 0)
                    if need.any():
                        m = int(need.sum())
                        use_j = rng.random(m) < 0.55
                        cur_actions[need] = np.where(
                            use_j, rng.choice(jump_actions, size=m), rng.integers(0, num_actions, size=m)
                        )
                        hold_left[need] = rng.integers(4, 15, size=m) if large_course else rng.integers(3, 11, size=m)
                    acts = np.where(waiting, 0, cur_actions)
                    wait_left = np.maximum(0, wait_left - 1)
                    hold_left = np.where(waiting, hold_left, hold_left - 1)
                    _, _, _, term, trunc, _ = task.step(acts)
                    if task.discovered_solution is not None:
                        sol = task.discovered_solution
                        ver = _verify_and_collect_discovered(
                            level_path, variant, sol["root_seed"], sol["actions"], verify_cfg
                        )
                        if ver["verified_success"]:
                            dt = time.perf_counter() - t0
                            print(
                                f"[Phase 1 RRT] STAR DISCOVERED & VERIFIED at {task.transitions:,} trans ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                                f"steps={ver['steps']} | cells={len(rrt_archive)}",
                                flush=True,
                            )
                            return {**sol, "verified": ver}, {
                                "explorer": "rrt",
                                "action_preset": action_preset,
                                "transitions": int(task.transitions),
                                "wall_seconds": round(dt, 2),
                                "sps": round(task.transitions / max(dt, 1e-6), 1),
                                "archive_cells": int(len(rrt_archive)),
                                "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                            }
                    alive &= ~(term | trunc)
                    if (st_i + 1) % offer_every == 0:
                        pos = task.env.observations[:, :3].astype(np.float64) * 50.0
                        d_now = np.linalg.norm(pos - task.goal, axis=1)
                        grd = task.env.observations[:, 12] > 0.5
                        hp = task.env.observations[:, 13].astype(np.float64)
                        for idx in np.flatnonzero(alive):
                            ii = int(idx)
                            fa = np.concatenate([task.env_prefix_actions[ii], np.asarray(task.env_seg_actions[ii], dtype=np.uint8)])
                            _offer_rrt(ii, pos[ii], float(d_now[ii]), bool(grd[ii]), float(hp[ii]), fa, int(task.env_root_seed[ii]))
                    if not alive.any():
                        break

                if task.transitions >= next_log:
                    dt = time.perf_counter() - t0
                    best_d = min((e["dist"] for e in rrt_archive.values()), default=999.0)
                    max_y = max((e["y"] for e in rrt_archive.values()), default=-999.0)
                    print(
                        f"[Phase 1 RRT] {task.transitions:,}/{max_transitions:,} ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                        f"cells={len(rrt_archive)} | route={task.stats['overall_best_route_frac']*100:.1f}% | "
                        f"min_dist={best_d:.1f}m | max_y={max_y:.1f}m | stars={task.stats['assisted_successes']}",
                        flush=True,
                    )
                    if next_log % 1_000_000 == 0:
                        _save_rrt(save_p, top_k=256)
                    next_log += 500_000
            _save_rrt(save_p, top_k=256)
            dt = time.perf_counter() - t0
            best_d = min((e["dist"] for e in rrt_archive.values()), default=999.0)
            max_y = max((e["y"] for e in rrt_archive.values()), default=-999.0)
            return None, {
                "explorer": "rrt",
                "action_preset": action_preset,
                "transitions": int(task.transitions),
                "wall_seconds": round(dt, 2),
                "sps": round(task.transitions / max(dt, 1e-6), 1),
                "archive_cells": int(len(rrt_archive)),
                "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                "min_archive_dist_m": float(best_d),
                "max_archive_y_m": float(max_y),
                "assisted_successes": int(task.stats["assisted_successes"]),
            }
        finally:
            for e in rrt_archive.values():
                e["snapshot"].close()
            rrt_archive.clear()


def run_phase1_discover(
    level_path: Path,
    variant: str,
    route: PolylineRoute,
    goal_pos: np.ndarray,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    explorer: str = "hybrid",
    num_envs: int = 128,
    max_transitions: int = 8_000_000,
    go_explore_limit: int = 8192,
    go_explore_start_fraction: float = 0.05,
    save_archive_path: Path | None = None,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[dict | None, dict]:
    """Phase 1: Pure Track-B Go-Explore archive discovery until first star or budget."""
    use_sticky = explorer in ("sticky_random", "hybrid")
    cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="go_explore_archive",
        obs_mode="vector" if use_sticky else obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=num_envs,
        go_explore_cell_m=2.0,
        go_explore_limit=go_explore_limit,
        go_explore_start_fraction=go_explore_start_fraction,
        go_explore_interval=5,
        go_explore_segment_steps=240 if use_sticky else 600,
        seed=seed,
    )
    verify_cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="full_start",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=1,
        seed=seed,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
    rng = np.random.default_rng(seed + 777)
    t0 = time.perf_counter()
    with BenchmarkTask(level_path, cfg, contract, route=route, goal_pos=goal_pos) as task:
        obs_shape = tuple(task.observation.shape[1:])
        num_actions = len(task.table)
        spawn_y = float(task.env.observations[0, 1] * 50.0)
        vertical_priority = (float(goal_pos[1]) - spawn_y) > 30.0
        agent = None
        if explorer == "ppo":
            pcfg = PolicyConfig(rollout=64, epochs=4, minibatch=512 if num_envs >= 128 else 256, entropy=0.04)
            agent = PolicyAgent(obs_shape, num_actions, pcfg, device=device)
        cur_actions = rng.integers(0, num_actions, size=num_envs, dtype=np.int64)
        hold_left = rng.integers(4, 15, size=num_envs, dtype=np.int64)
        next_log = 500_000
        best_seen_d = 9999.0
        best_seen_y = -9999.0
        last_improve_t = 0
        bursts = 0
        while task.transitions < max_transitions:
            if agent is not None:
                actions = agent.act(task.observation, deterministic=False)
            else:
                expired = hold_left <= 0
                if expired.any():
                    n_exp = int(expired.sum())
                    cur_actions[expired] = rng.integers(0, num_actions, size=n_exp, dtype=np.int64)
                    hold_left[expired] = rng.integers(4, 15, size=n_exp, dtype=np.int64)
                actions = cur_actions
                hold_left -= 1
            s, r, ns, term, trunc, _ = task.step(actions)
            if agent is not None:
                agent.observe(s, actions, r, ns, term, trunc)
                agent.update(rng)
            else:
                done = term | trunc
                if done.any():
                    hold_left[done] = 0
            if task.discovered_solution is not None:
                sol = task.discovered_solution
                ver = _verify_and_collect_discovered(
                    level_path, variant, sol["root_seed"], sol["actions"], verify_cfg
                )
                if ver["verified_success"]:
                    dt = time.perf_counter() - t0
                    print(
                        f"[Phase 1] STAR DISCOVERED & VERIFIED at {task.transitions:,} trans ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                        f"steps={ver['steps']} | cells={len(task.archive)} | bursts={bursts} | kind={sol['kind']}",
                        flush=True,
                    )
                    return {**sol, "verified": ver}, {
                        "explorer": explorer,
                        "action_preset": action_preset,
                        "transitions": int(task.transitions),
                        "wall_seconds": round(dt, 2),
                        "sps": round(task.transitions / max(dt, 1e-6), 1),
                        "archive_cells": int(len(task.archive)),
                        "frontier_bursts": bursts,
                        "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                        "full_start_best_route_frac": float(task.stats["full_start_best_route_frac"]),
                        "assisted_successes": int(task.stats["assisted_successes"]),
                        "full_start_successes": int(task.stats["full_start_successes"]),
                    }
            if task.transitions >= next_log:
                dt = time.perf_counter() - t0
                best_d = min((e["dist"] for e in task.archive.values()), default=999.0)
                max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
                if best_d < best_seen_d - 0.5 or max_y > best_seen_y + 0.8:
                    best_seen_d = min(best_seen_d, best_d)
                    best_seen_y = max(best_seen_y, max_y)
                    last_improve_t = task.transitions
                print(
                    f"[Phase 1] {task.transitions:,}/{max_transitions:,} ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                    f"cells={len(task.archive)} | route={task.stats['overall_best_route_frac']*100:.1f}% | "
                    f"min_dist={best_d:.1f}m | max_y={max_y:.1f}m | bursts={bursts} | stars={task.stats['assisted_successes']}",
                    flush=True,
                )
                next_log += 500_000
                # Alternate Frontier Burst (fast broad leap) and Chained Evolutionary Climb (GA/CEM)
                if explorer == "hybrid" and (task.transitions - last_improve_t) >= 450_000:
                    bursts += 1
                    if bursts % 2 == 1:
                        _frontier_burst(
                            task,
                            rng,
                            num_actions,
                            burst_steps=260 if vertical_priority else 180,
                            rounds=6,
                            vertical_priority=vertical_priority,
                        )
                    else:
                        _evolutionary_frontier_climb(
                            task,
                            rng,
                            num_actions,
                            vertical_priority=vertical_priority,
                            horizon=240 if vertical_priority else 180,
                            macro_len=6,
                            generations=12,
                            refresh_every=3,
                        )
                    last_improve_t = task.transitions
                    # Re-check immediately after burst
                    if task.discovered_solution is not None:
                        sol = task.discovered_solution
                        ver = _verify_and_collect_discovered(
                            level_path, variant, sol["root_seed"], sol["actions"], verify_cfg
                        )
                        if ver["verified_success"]:
                            dt = time.perf_counter() - t0
                            print(
                                f"[Phase 1] STAR DISCOVERED IN FRONTIER BURST #{bursts} at {task.transitions:,} trans ({dt:.1f}s) | "
                                f"steps={ver['steps']} | cells={len(task.archive)}",
                                flush=True,
                            )
                            return {**sol, "verified": ver}, {
                                "explorer": explorer,
                                "action_preset": action_preset,
                                "transitions": int(task.transitions),
                                "wall_seconds": round(dt, 2),
                                "sps": round(task.transitions / max(dt, 1e-6), 1),
                                "archive_cells": int(len(task.archive)),
                                "frontier_bursts": bursts,
                                "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                                "full_start_best_route_frac": float(task.stats["full_start_best_route_frac"]),
                                "assisted_successes": int(task.stats["assisted_successes"]),
                                "full_start_successes": int(task.stats["full_start_successes"]),
                            }
        dt = time.perf_counter() - t0
        best_d = min((e["dist"] for e in task.archive.values()), default=999.0)
        max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
        if save_archive_path is not None:
            saved_n = _save_frontier_archive(task, save_archive_path, top_k=128)
            print(f"[Phase 1A] Saved {saved_n} top frontier cells (max_y={max_y:.1f}m) to {save_archive_path}", flush=True)
        return None, {
            "explorer": explorer,
            "action_preset": action_preset,
            "transitions": int(task.transitions),
            "wall_seconds": round(dt, 2),
            "sps": round(task.transitions / max(dt, 1e-6), 1),
            "archive_cells": int(len(task.archive)),
            "frontier_bursts": bursts,
            "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
            "full_start_best_route_frac": float(task.stats["full_start_best_route_frac"]),
            "min_archive_dist_m": float(best_d),
            "max_archive_y_m": float(max_y),
            "assisted_successes": int(task.stats["assisted_successes"]),
            "full_start_successes": int(task.stats["full_start_successes"]),
        }


def run_phase2_robustify(
    level_path: Path,
    variant: str,
    eval_route: PolylineRoute,
    goal_pos: np.ndarray,
    discovered: dict,
    out_dir: Path,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    recurrent: bool = True,
    hidden: int = 256,
    num_envs: int = 128,
    bc_epochs: int = 300,
    ppo_transitions: int = 1_500_000,
    eval_every: int = 250_000,
    eval_episodes: int = 16,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    """Phase 2: Self-imitation warm-start + closed-loop PPO robustification on agent's own trajectory."""
    ver = discovered["verified"]
    demo_obs = ver["obs"]
    demo_act = ver["actions"]
    demo_pos = ver["positions"]

    # Build a SELF-DISCOVERED polyline route (zero human waypoints!)
    cleaned = erase_loops(demo_pos, radius=1.5)
    self_wps = resample_polyline(cleaned, spacing=2.5)
    self_route = PolylineRoute(self_wps, corridor_radius=6.0, lookahead=12.0, lookbehind=4.0)

    cfg = BenchmarkConfig(
        track="known_route",
        reward_mode="waypoint_discrete",
        spawn_mode="full_start",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=num_envs,
        max_episode_steps=max(2400, len(demo_act) + 200),
        idle_limit=0,
        seed=seed,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
    obs_shape = tuple(demo_obs.shape[1:])
    num_actions = len(action_table(cfg.action_preset))
    pcfg = PolicyConfig(
        hidden=hidden,
        rollout=64,
        epochs=4,
        minibatch=512 if num_envs >= 128 else 256,
        lr=3e-4,
        gamma=0.997,
        recurrent=recurrent,
    )
    agent = PolicyAgent(obs_shape, num_actions, pcfg, device=device)

    # Stage 2a: Supervised Self-Imitation (BC) on the agent's OWN discovered trajectory
    t0 = time.perf_counter()
    obs_t = torch.as_tensor(demo_obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(demo_act, dtype=torch.long, device=device)
    bc_opt = torch.optim.Adam(agent.model.parameters(), lr=3e-3 if recurrent else 1e-3, eps=1e-5, fused=(device == "cuda"))
    bc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=max(1, bc_epochs), eta_min=1e-4)
    n_demo = len(demo_act)
    rng = np.random.default_rng(seed + 999)
    acc = 0.0
    if recurrent:
        # Fast cuDNN nn.GRU synced with RecurrentActorCritic.memory (GRUCell):
        # 100% mathematically identical to GRUCell, ~500x faster full-sequence BPTT!
        fast_gru = torch.nn.GRU(agent.model.feature_size, hidden, num_layers=1).to(device)
        with torch.no_grad():
            fast_gru.weight_ih_l0.copy_(agent.model.memory.weight_ih)
            fast_gru.weight_hh_l0.copy_(agent.model.memory.weight_hh)
            fast_gru.bias_ih_l0.copy_(agent.model.memory.bias_ih)
            fast_gru.bias_hh_l0.copy_(agent.model.memory.bias_hh)
        fast_params = list(agent.model.encoder.parameters()) + list(fast_gru.parameters()) + list(agent.model.actor.parameters())
        fast_opt = torch.optim.Adam(fast_params, lr=3e-3, eps=1e-5, fused=(device == "cuda"))
        fast_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fast_opt, T_max=max(1, bc_epochs), eta_min=1e-4)
        for ep in range(bc_epochs):
            feats = agent.model.encode(obs_t).unsqueeze(1)  # (T, 1, F)
            out_seq, _ = fast_gru(feats)  # (T, 1, H)
            logits = agent.model.actor(out_seq.squeeze(1))  # (T, A)
            loss = F.cross_entropy(logits, act_t)
            fast_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_params, 1.0)
            fast_opt.step()
            fast_sched.step()
            if (ep + 1) % 25 == 0 or ep == bc_epochs - 1:
                with torch.no_grad():
                    n_err = int((logits.argmax(dim=-1) != act_t).sum().item())
                    acc = 1.0 - n_err / max(1, n_demo)
                if n_err == 0 and float(loss.item()) < 5e-4:
                    print(f"[Phase 2a BC] EXACT 0/{n_demo} errors (loss={loss.item():.5f}) reached at epoch {ep + 1} ({time.perf_counter()-t0:.1f}s)!", flush=True)
                    break
        # Copy trained weights back into agent.model.memory (GRUCell)
        with torch.no_grad():
            agent.model.memory.weight_ih.copy_(fast_gru.weight_ih_l0)
            agent.model.memory.weight_hh.copy_(fast_gru.weight_hh_l0)
            agent.model.memory.bias_ih.copy_(fast_gru.bias_ih_l0)
            agent.model.memory.bias_hh.copy_(fast_gru.bias_hh_l0)
    else:
        for ep in range(bc_epochs):
            perm = torch.as_tensor(rng.permutation(n_demo), dtype=torch.long, device=device)
            for st in range(0, n_demo, 256):
                idx = perm[st : st + 256]
                logits, _ = agent.model(obs_t[idx])
                loss = F.cross_entropy(logits, act_t[idx])
                bc_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
                bc_opt.step()
            bc_sched.step()
        with torch.no_grad():
            acc = float((agent.model(obs_t)[0].argmax(dim=-1) == act_t).float().mean().item())
    bc_dt = time.perf_counter() - t0

    def _eval_now(step_tag: int) -> tuple[dict, dict]:
        agent.hidden = None
        g = evaluate_policy_full_start(
            lambda o: agent.act(o, deterministic=True),
            level_path,
            variant,
            eval_route,
            goal_pos,
            cfg,
            contract,
            episodes=eval_episodes,
            eval_seed=1000,
            reset_fn=agent.reset_memory,
        )
        agent.hidden = None
        sp = evaluate_policy_full_start(
            lambda o: agent.act(o, deterministic=False),
            level_path,
            variant,
            eval_route,
            goal_pos,
            cfg,
            contract,
            episodes=eval_episodes,
            eval_seed=1000,
            reset_fn=agent.reset_memory,
        )
        agent.hidden = None
        print(
            f"[Phase 2 @{step_tag:,}] greedy={g['successes']}/{g['episodes']} ({g['mean_route_progress']*100:.1f}%) | "
            f"sampled={sp['successes']}/{sp['episodes']} ({sp['mean_route_progress']*100:.1f}%)",
            flush=True,
        )
        return g, sp

    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = (-1, -1.0)
    best_greedy, best_sampled = _eval_now(0)
    print(f"[Phase 2a BC] {bc_epochs} epochs in {bc_dt:.1f}s | self-imitation acc={acc*100:.1f}%", flush=True)

    def _maybe_save(step_tag: int, g: dict, sp: dict):
        nonlocal best_score, best_greedy, best_sampled
        sc = (int(g["successes"]), float(g["mean_route_progress"]))
        if sc > best_score:
            best_score = sc
            best_greedy, best_sampled = g, sp
            torch.save(
                {
                    "algorithm": "go_explore_phase2_ppo",
                    "obs_shape": list(obs_shape),
                    "num_actions": num_actions,
                    "config": asdict(pcfg),
                    "model": agent.model.state_dict(),
                    "step": step_tag,
                    "greedy_eval": g,
                    "sampled_eval": sp,
                },
                out_dir / "best.pt",
            )

    _maybe_save(0, best_greedy, best_sampled)

    # Stage 2b: Closed-loop PPO + Self-Imitation anchor loss from canonical full_start
    t_ppo = time.perf_counter()
    if best_greedy["successes"] < eval_episodes and ppo_transitions > 0:
        with BenchmarkTask(level_path, cfg, contract, route=self_route, goal_pos=goal_pos) as task:
            next_eval = eval_every
            while task.transitions < ppo_transitions:
                actions = agent.act(task.observation, deterministic=False)
                s, r, ns, term, trunc, _ = task.step(actions)
                agent.observe(s, actions, r, ns, term, trunc)
                info = agent.update(rng)
                if info is not None and not recurrent:
                    # 2 lightweight self-imitation anchor steps on agent's own discovered trajectory
                    for _ in range(2):
                        idx = torch.as_tensor(rng.integers(0, n_demo, size=min(256, n_demo)), dtype=torch.long, device=device)
                        logits, _ = agent.model(obs_t[idx])
                        sil_ce = 0.25 * F.cross_entropy(logits, act_t[idx])
                        agent.optimizer.zero_grad(set_to_none=True)
                        sil_ce.backward()
                        torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
                        agent.optimizer.step()
                if task.transitions >= next_eval:
                    g, sp = _eval_now(task.transitions)
                    _maybe_save(task.transitions, g, sp)
                    next_eval += eval_every
                    if g["successes"] == eval_episodes and sp["successes"] == eval_episodes:
                        break
            final_g, final_sp = _eval_now(task.transitions)
            _maybe_save(task.transitions, final_g, final_sp)
            ppo_trans_done = int(task.transitions)
    else:
        final_g, final_sp = best_greedy, best_sampled
        ppo_trans_done = 0

    torch.save(
        {
            "algorithm": "go_explore_phase2_ppo",
            "obs_shape": list(obs_shape),
            "num_actions": num_actions,
            "config": asdict(pcfg),
            "model": agent.model.state_dict(),
            "step": ppo_trans_done,
            "greedy_eval": final_g,
            "sampled_eval": final_sp,
        },
        out_dir / "final.pt",
    )
    return {
        "bc_epochs": bc_epochs,
        "bc_acc": round(acc, 4),
        "bc_seconds": round(bc_dt, 2),
        "ppo_transitions": ppo_trans_done,
        "ppo_seconds": round(time.perf_counter() - t_ppo, 2),
        "best_greedy": best_greedy,
        "best_sampled": best_sampled,
        "final_greedy": final_g,
        "final_sampled": final_sp,
        "checkpoint": str(out_dir / "best.pt"),
    }


def evaluate_transfer(
    checkpoint_path: Path,
    source_level: Path,
    target_level: Path,
    target_variant: str,
    target_sequence: Path | None,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    episodes: int = 16,
    device: str = "cuda",
) -> dict:
    """Zero-shot transfer of a closed-loop policy to a target level under both source & target controllers."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    pcfg = PolicyConfig(**ckpt["config"])
    agent = PolicyAgent(tuple(ckpt["obs_shape"]), int(ckpt["num_actions"]), pcfg, device=device)
    agent.model.load_state_dict(ckpt["model"])
    agent.model.eval()

    route, _, goal_pos = build_reference_route_and_anchors(
        target_level,
        target_variant,
        target_sequence if (target_sequence and target_sequence.is_file()) else None,
        capture_snapshots=False,
    )
    cfg = BenchmarkConfig(
        track="known_route",
        reward_mode="waypoint_discrete",
        spawn_mode="full_start",
        obs_mode=obs_mode,
        action_preset=action_preset,
        variant=target_variant,
        num_envs=1,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)

    def _run_eval_on(lvl: Path) -> dict:
        agent.hidden = None
        g = evaluate_policy_full_start(
            lambda o: agent.act(o, deterministic=True),
            lvl,
            target_variant,
            route,
            goal_pos,
            cfg,
            contract,
            episodes=episodes,
            eval_seed=1000,
            reset_fn=agent.reset_memory,
        )
        agent.hidden = None
        sp = evaluate_policy_full_start(
            lambda o: agent.act(o, deterministic=False),
            lvl,
            target_variant,
            route,
            goal_pos,
            cfg,
            contract,
            episodes=episodes,
            eval_seed=1000,
            reset_fn=agent.reset_memory,
        )
        agent.hidden = None
        return {"greedy": g, "sampled": sp}

    # 1. Target geometry + SOURCE (N64) controller
    src_doc = json.loads(source_level.read_text(encoding="utf-8-sig"))
    tgt_doc = json.loads(target_level.read_text(encoding="utf-8-sig"))
    n64_on_ds = dict(tgt_doc)
    n64_on_ds["physics_profile"] = src_doc.get("physics_profile", "mario64")
    if "player_physics" in src_doc:
        n64_on_ds["player_physics"] = src_doc["player_physics"]
    n64_on_ds.pop("character", None)
    # Strip DS-only collectibles (e.g. cap_wario, power_flower) when loading under N64 profile
    allowed_kinds = {"star", "coin", "red_coin", "one_up"}
    n64_on_ds["collectibles"] = [
        c for c in tgt_doc.get("collectibles", []) if c.get("kind") in allowed_kinds
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_lvl = Path(tmp) / "target_with_source_controller.json"
        tmp_lvl.write_text(json.dumps(n64_on_ds), encoding="utf-8")
        res_src_ctrl = _run_eval_on(tmp_lvl)

    # 2. Target geometry + TARGET (DS Mario) native controller
    res_tgt_ctrl = _run_eval_on(target_level)
    return {
        "source_level": str(source_level.name),
        "target_level": str(target_level.name),
        "target_variant": target_variant,
        "source_controller_on_target_geometry": res_src_ctrl,
        "target_controller_on_target_geometry": res_tgt_ctrl,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--sequence", type=Path, default=None, help="Read-only reference route for evaluation ruler only")
    parser.add_argument("--study", required=True)
    parser.add_argument("--obs", default="lidar", choices=("vector", "lidar"))
    parser.add_argument("--action-preset", default="platformer54")
    parser.add_argument("--explorer", default="hybrid", choices=("hybrid", "hybrid_ppo", "rrt", "sticky_random", "ppo"))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--phase1-transitions", type=int, default=8_000_000)
    parser.add_argument("--stage1b-transitions", type=int, default=12_000_000)
    parser.add_argument("--frontier-archive", type=Path, default=None, help="Path to save/load persistent frontier archive JSON")
    parser.add_argument("--go-explore-limit", type=int, default=8192)
    parser.add_argument("--go-explore-start-fraction", type=float, default=0.05)
    parser.add_argument("--phase2-transitions", type=int, default=1_500_000)
    parser.add_argument("--bc-epochs", type=int, default=300)
    parser.add_argument("--phase2-mlp", action="store_true", help="Use feed-forward MLP instead of GRU in Phase 2")
    parser.add_argument("--load-trajectory", type=Path, default=None, help="Skip Phase 1 and load a previously self-discovered trajectory JSON")
    parser.add_argument("--eval-every", type=int, default=250_000)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--transfer-level", type=Path, default=None)
    parser.add_argument("--transfer-variant", default=None)
    parser.add_argument("--transfer-sequence", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    route, _, goal_pos = build_reference_route_and_anchors(
        args.level,
        args.variant,
        args.sequence if (args.sequence and args.sequence.is_file()) else None,
        capture_snapshots=False,
    )
    out_dir = ROOT / "runs" / args.study
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.load_trajectory is not None and args.load_trajectory.is_file():
        tdoc = json.loads(args.load_trajectory.read_text(encoding="utf-8-sig"))
        verify_cfg = BenchmarkConfig(
            track="unknown_route",
            reward_mode="go_explore_plus_dist3d_plus_novelty",
            spawn_mode="full_start",
            obs_mode=args.obs,
            action_preset=args.action_preset,
            variant=args.variant,
            num_envs=1,
            seed=args.seed,
        )
        acts = np.asarray(tdoc["actions"], dtype=np.uint8)
        ver = _verify_and_collect_discovered(
            args.level, args.variant, int(tdoc["root_seed"]), acts, verify_cfg
        )
        if not ver["verified_success"]:
            raise RuntimeError(f"Loaded trajectory {args.load_trajectory} failed verification")
        discovered = {
            "root_seed": int(tdoc["root_seed"]),
            "actions": acts,
            "steps": int(ver["steps"]),
            "transitions_at_discovery": int(tdoc.get("transitions_at_discovery", 0)),
            "verified": ver,
        }
        p1_stats = {
            "loaded_from": str(args.load_trajectory),
            "transitions": int(tdoc.get("transitions_at_discovery", 0)),
            "verified_steps": int(ver["steps"]),
        }
        print(f"[Phase 1] Loaded verified self-discovered trajectory ({ver['steps']} steps) from {args.load_trajectory}", flush=True)
    else:
        arc_path = args.frontier_archive or (out_dir / "frontier_archive.json")
        if args.explorer == "rrt":
            discovered, p1_stats = run_phase1_rrt_climb(
                args.level,
                args.variant,
                route,
                goal_pos,
                args.frontier_archive if (args.frontier_archive and args.frontier_archive.is_file()) else None,
                obs_mode=args.obs,
                action_preset=args.action_preset,
                num_envs=args.num_envs,
                max_transitions=args.phase1_transitions,
                max_cells=args.go_explore_limit,
                seed=args.seed,
            )
        elif args.explorer == "hybrid_ppo" and args.frontier_archive is not None and args.frontier_archive.is_file():
            discovered = None
            p1_stats = {"skipped_stage1a": True, "loaded_archive": str(arc_path)}
        else:
            discovered, p1_stats = run_phase1_discover(
                args.level,
                args.variant,
                route,
                goal_pos,
                obs_mode=args.obs,
                action_preset=args.action_preset,
                explorer="hybrid" if args.explorer == "hybrid_ppo" else args.explorer,
                num_envs=args.num_envs,
                max_transitions=args.phase1_transitions,
                go_explore_limit=args.go_explore_limit,
                go_explore_start_fraction=args.go_explore_start_fraction,
                save_archive_path=arc_path,
                seed=args.seed,
                device=args.device,
            )
        if discovered is None and args.explorer == "hybrid_ppo" and arc_path.is_file():
            discovered, p1b_stats = run_phase1b_ppo_climb(
                args.level,
                args.variant,
                route,
                goal_pos,
                arc_path,
                obs_mode=args.obs,
                action_preset=args.action_preset,
                num_envs=args.num_envs,
                max_transitions=args.stage1b_transitions,
                go_explore_limit=args.go_explore_limit,
                seed=args.seed,
                device=args.device,
            )
            p1_stats = {"stage1a": p1_stats, "stage1b": p1b_stats}

    payload: dict = {
        "study": args.study,
        "level": str(args.level.name),
        "variant": args.variant,
        "obs_mode": args.obs,
        "seed": args.seed,
        "phase1": p1_stats,
        "discovered_star": discovered is not None,
    }

    if discovered is not None:
        traj_path = out_dir / "discovered_trajectory.json"
        traj_path.write_text(
            json.dumps(
                {
                    "level": str(args.level.name),
                    "variant": args.variant,
                    "root_seed": int(discovered["root_seed"]),
                    "steps": int(discovered["verified"]["steps"]),
                    "actions": [int(a) for a in discovered["actions"]],
                    "transitions_at_discovery": int(discovered["transitions_at_discovery"]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        payload["discovered_trajectory"] = str(traj_path)
        payload["discovered_steps"] = int(discovered["verified"]["steps"])
        p2 = run_phase2_robustify(
            args.level,
            args.variant,
            route,
            goal_pos,
            discovered,
            out_dir,
            obs_mode=args.obs,
            action_preset=args.action_preset,
            recurrent=not args.phase2_mlp,
            num_envs=args.num_envs,
            bc_epochs=args.bc_epochs,
            ppo_transitions=args.phase2_transitions,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            device=args.device,
        )
        payload["phase2"] = p2
        if args.transfer_level is not None and args.transfer_variant is not None:
            tr = evaluate_transfer(
                Path(p2["checkpoint"]),
                args.level,
                args.transfer_level,
                args.transfer_variant,
                args.transfer_sequence,
                obs_mode=args.obs,
                action_preset=args.action_preset,
                episodes=args.eval_episodes,
                device=args.device,
            )
            payload["transfer"] = tr
            print(
                f"[Transfer {args.transfer_level.name}:{args.transfer_variant}] "
                f"source_ctrl greedy={tr['source_controller_on_target_geometry']['greedy']['successes']}/{args.eval_episodes} "
                f"({tr['source_controller_on_target_geometry']['greedy']['mean_route_progress']*100:.1f}%) | "
                f"target_ctrl greedy={tr['target_controller_on_target_geometry']['greedy']['successes']}/{args.eval_episodes} "
                f"({tr['target_controller_on_target_geometry']['greedy']['mean_route_progress']*100:.1f}%)",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Go-Explore solver report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
