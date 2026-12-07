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
            k_y = min(32, len(entries))
            top_y = np.argpartition(-ys, k_y - 1)[:k_y]
            # Sort top-32 highest-y cells by least chosen so bursts explore all ledges around the spiral
            order = np.argsort(chosen[top_y])
            pool = top_y[order[: min(16, len(order))]]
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

        # 35% of envs wait 15..120 frames first (to ride moving clock hands/elevators/Thwomp)
        wait_left = np.where(rng.random(n) < 0.35, rng.integers(15, 120, size=n), 0)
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
                # Trigger a focused Frontier Burst whenever stalled for >= 450k transitions
                if explorer == "hybrid" and (task.transitions - last_improve_t) >= 450_000:
                    bursts += 1
                    _frontier_burst(
                        task,
                        rng,
                        num_actions,
                        burst_steps=280 if vertical_priority else 180,
                        rounds=6,
                        vertical_priority=vertical_priority,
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
        # Step 1: fast parallel chunked pre-training (32 chunks in parallel) for 60% of epochs,
        # then full-sequence ordered BPTT fine-tuning until exact 0 errors on t=0..T-1!
        chunk = 128
        starts = list(range(0, n_demo, chunk))
        padded_len = len(starts) * chunk
        pad_obs = torch.zeros((padded_len, obs_t.shape[1]), dtype=torch.float32, device=device)
        pad_act = torch.full((padded_len,), -100, dtype=torch.long, device=device)
        pad_obs[:n_demo] = obs_t
        pad_act[:n_demo] = act_t
        batched_obs = pad_obs.view(len(starts), chunk, -1).transpose(0, 1).contiguous()  # (chunk, B, D)
        batched_act = pad_act.view(len(starts), chunk).transpose(0, 1).contiguous()  # (chunk, B)

        pre_epochs = max(1, int(bc_epochs * 0.6))
        for ep in range(pre_epochs):
            h_cur = torch.zeros((len(starts), hidden), device=device)
            feats = agent.model.encode(batched_obs.reshape(-1, obs_t.shape[1])).view(chunk, len(starts), -1)
            mems = []
            for t_i in range(chunk):
                h_cur = agent.model.memory(feats[t_i], h_cur)
                mems.append(h_cur)
            logits = agent.model.actor(torch.stack(mems, dim=0))  # (chunk, B, A)
            loss = F.cross_entropy(logits.reshape(-1, num_actions), batched_act.reshape(-1), ignore_index=-100)
            bc_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
            bc_opt.step()
            bc_sched.step()

        # Step 2: ordered sequential BPTT carrying exact hidden state across chunks until 0 errors
        for ep in range(pre_epochs, bc_epochs):
            h = torch.zeros((1, hidden), device=device)
            feats_all = agent.model.encode(obs_t)
            for st in range(0, n_demo, chunk):
                en = min(n_demo, st + chunk)
                h_cur = h.detach()
                mems = []
                # Re-encode chunk inside graph for gradient flow through encoder
                feats_c = agent.model.encode(obs_t[st:en])
                for t_i in range(en - st):
                    h_cur = agent.model.memory(feats_c[t_i : t_i + 1], h_cur)
                    mems.append(h_cur)
                h = h_cur
                logits = agent.model.actor(torch.cat(mems, dim=0))
                loss = F.cross_entropy(logits, act_t[st:en])
                bc_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
                bc_opt.step()
            bc_sched.step()
            if (ep - pre_epochs) % 10 == 9 or ep == bc_epochs - 1:
                with torch.no_grad():
                    h_cur = torch.zeros((1, hidden), device=device)
                    feats = agent.model.encode(obs_t)
                    preds = []
                    for t_i in range(n_demo):
                        h_cur = agent.model.memory(feats[t_i : t_i + 1], h_cur)
                        preds.append(agent.model.actor(h_cur).argmax(dim=-1))
                    n_err = int((torch.cat(preds) != act_t).sum().item())
                    acc = 1.0 - n_err / max(1, n_demo)
                if n_err == 0:
                    print(f"[Phase 2a BC] EXACT 0/{n_demo} errors reached at epoch {ep + 1}!", flush=True)
                    break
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
    parser.add_argument("--explorer", default="hybrid", choices=("hybrid", "sticky_random", "ppo"))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--phase1-transitions", type=int, default=8_000_000)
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
        discovered, p1_stats = run_phase1_discover(
            args.level,
            args.variant,
            route,
            goal_pos,
            obs_mode=args.obs,
            action_preset=args.action_preset,
            explorer=args.explorer,
            num_envs=args.num_envs,
            max_transitions=args.phase1_transitions,
            go_explore_limit=args.go_explore_limit,
            go_explore_start_fraction=args.go_explore_start_fraction,
            seed=args.seed,
            device=args.device,
        )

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
