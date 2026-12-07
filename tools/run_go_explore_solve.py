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


def run_phase1_discover(
    level_path: Path,
    variant: str,
    route: PolylineRoute,
    goal_pos: np.ndarray,
    *,
    obs_mode: str = "lidar",
    action_preset: str = "platformer54",
    explorer: str = "sticky_random",
    num_envs: int = 128,
    max_transitions: int = 8_000_000,
    go_explore_limit: int = 8192,
    go_explore_start_fraction: float = 0.05,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[dict | None, dict]:
    """Phase 1: Pure Track-B Go-Explore archive discovery until first star or budget."""
    cfg = BenchmarkConfig(
        track="unknown_route",
        reward_mode="go_explore_plus_dist3d_plus_novelty",
        spawn_mode="go_explore_archive",
        obs_mode="vector" if explorer == "sticky_random" else obs_mode,
        action_preset=action_preset,
        variant=variant,
        num_envs=num_envs,
        go_explore_cell_m=2.0,
        go_explore_limit=go_explore_limit,
        go_explore_start_fraction=go_explore_start_fraction,
        go_explore_interval=5,
        go_explore_segment_steps=240 if explorer == "sticky_random" else 600,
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
        agent = None
        if explorer == "ppo":
            pcfg = PolicyConfig(rollout=64, epochs=4, minibatch=512 if num_envs >= 128 else 256, entropy=0.04)
            agent = PolicyAgent(obs_shape, num_actions, pcfg, device=device)
        cur_actions = rng.integers(0, num_actions, size=num_envs, dtype=np.int64)
        hold_left = rng.integers(4, 15, size=num_envs, dtype=np.int64)
        next_log = 500_000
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
                        f"steps={ver['steps']} | cells={len(task.archive)} | kind={sol['kind']}",
                        flush=True,
                    )
                    return {**sol, "verified": ver}, {
                        "explorer": explorer,
                        "action_preset": action_preset,
                        "transitions": int(task.transitions),
                        "wall_seconds": round(dt, 2),
                        "sps": round(task.transitions / max(dt, 1e-6), 1),
                        "archive_cells": int(len(task.archive)),
                        "overall_best_route_frac": float(task.stats["overall_best_route_frac"]),
                        "full_start_best_route_frac": float(task.stats["full_start_best_route_frac"]),
                        "assisted_successes": int(task.stats["assisted_successes"]),
                        "full_start_successes": int(task.stats["full_start_successes"]),
                    }
            if task.transitions >= next_log:
                dt = time.perf_counter() - t0
                best_d = min((e["dist"] for e in task.archive.values()), default=999.0)
                max_y = max((e.get("y", -999.0) for e in task.archive.values()), default=-999.0)
                print(
                    f"[Phase 1] {task.transitions:,}/{max_transitions:,} ({dt:.1f}s, {task.transitions/dt:.0f} sps) | "
                    f"cells={len(task.archive)} | route={task.stats['overall_best_route_frac']*100:.1f}% | "
                    f"min_dist={best_d:.1f}m | max_y={max_y:.1f}m | stars={task.stats['assisted_successes']}",
                    flush=True,
                )
                next_log += 500_000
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
    num_envs: int = 128,
    bc_epochs: int = 120,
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
        seed=seed,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
    obs_shape = tuple(demo_obs.shape[1:])
    num_actions = len(action_table(cfg.action_preset))
    pcfg = PolicyConfig(rollout=64, epochs=4, minibatch=512 if num_envs >= 128 else 256, lr=3e-4, gamma=0.997)
    agent = PolicyAgent(obs_shape, num_actions, pcfg, device=device)

    # Stage 2a: Supervised Self-Imitation (BC) on the agent's OWN discovered trajectory
    t0 = time.perf_counter()
    obs_t = torch.as_tensor(demo_obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(demo_act, dtype=torch.long, device=device)
    bc_opt = torch.optim.Adam(agent.model.parameters(), lr=1e-3, eps=1e-5)
    n_demo = len(demo_act)
    rng = np.random.default_rng(seed + 999)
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
    with torch.no_grad():
        acc = float((agent.model(obs_t)[0].argmax(dim=-1) == act_t).float().mean().item())
    bc_dt = time.perf_counter() - t0

    def _eval_now(step_tag: int) -> tuple[dict, dict]:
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
        )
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
        )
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
                if info is not None:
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
        )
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
        )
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
    parser.add_argument("--explorer", default="sticky_random", choices=("sticky_random", "ppo"))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--phase1-transitions", type=int, default=8_000_000)
    parser.add_argument("--go-explore-limit", type=int, default=8192)
    parser.add_argument("--go-explore-start-fraction", type=float, default=0.05)
    parser.add_argument("--phase2-transitions", type=int, default=1_500_000)
    parser.add_argument("--bc-epochs", type=int, default=120)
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
