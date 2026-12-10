"""Execute Two-Track controlled RL benchmarks on Sweet Sweet (or any stage) with Experiment Tracking.

Track A (`known_route`):
  - Reward modes: waypoint_discrete, route_continuous_ratchet, route_potential,
                  smg_rl_recipe, mario64ds_rl_recipe
  - Spawn modes:  full_start, random_anchor, reverse_curriculum
  - Learners:     ppo, ppo_gru, btr, bbf_lite, qrdqn, ga, es, world_model

Track B (`unknown_route`, zero waypoints/demonstration in training reward or spawn):
  - Reward modes: sparse_only, dist3d_ratchet, dist3d_potential, novelty_count,
                  novelty_rnd_ngu, go_explore, dist3d_plus_novelty,
                  go_explore_plus_novelty, go_explore_plus_dist3d_plus_novelty
  - Spawn modes:  full_start, go_explore_archive
  - Learners:     ppo, ppo_gru, btr, bbf_lite, qrdqn, ga, es, world_model

Strict invariant reward contract across EVERY arm:
  - death_penalty = 0.0
  - damage_penalty = 1.0 (identical across all arms)
  - goal_reward = 50.0 (identical across all arms)
  - step_cost = 0.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.benchmark_suite import (
    BenchmarkConfig,
    InvariantRewardContract,
    build_reference_route_and_anchors,
)
from mario_rl.learners import ALL_ALGORITHMS, run_benchmark_arm
from mario_rl.tracking import aggregate_study, format_markdown_table


def track_a_specs(obs_mode: str = "lidar") -> list[dict]:
    """Track A (Known Route): reward types x spawn regimes x all learners on Sweet Sweet."""
    specs = [
        # 1. Reward formulation comparison (fixed PPO, full_start)
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "waypoint_discrete", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo_sil", "reward_mode": "waypoint_discrete", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_continuous_ratchet", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_potential", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "mario64ds_rl_recipe", "spawn_mode": "full_start"},
        # 2. Spawn / curriculum comparison (fixed PPO + route_continuous_ratchet)
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_continuous_ratchet", "spawn_mode": "random_anchor"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_continuous_ratchet", "spawn_mode": "reverse_curriculum"},
        # 3. Full learner comparison on smg-rl recipe (full_start — mirrors smg-rl benchmark-6h-plan)
        {"track": "known_route", "algorithm": "ppo_gru", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "btr", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "btr", "reward_mode": "waypoint_discrete", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "bbf_lite", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "qrdqn", "reward_mode": "mario64ds_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ga", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "es", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "world_model", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        # 4. BTR under reverse_curriculum & random_anchor
        {"track": "known_route", "algorithm": "btr", "reward_mode": "smg_rl_recipe", "spawn_mode": "reverse_curriculum"},
    ]
    for s in specs:
        s["obs_mode"] = obs_mode
    return specs


def track_b_specs(obs_mode: str = "lidar") -> list[dict]:
    """Track B (Unknown Route, zero waypoints/demonstrations): exploration rewards x learners."""
    specs = [
        # 1. Unknown-route exploration rewards (fixed PPO, full_start / go_explore)
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "sparse_only", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "dist3d_ratchet", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "dist3d_potential", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "novelty_count", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "novelty_rnd_ngu", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "go_explore", "spawn_mode": "go_explore_archive"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "go_explore_plus_novelty", "spawn_mode": "go_explore_archive"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "go_explore_plus_dist3d_plus_novelty", "spawn_mode": "go_explore_archive"},
        # 2. Cross-learner comparison on unknown route (dist3d_plus_novelty & go_explore_plus_dist3d_plus_novelty)
        {"track": "unknown_route", "algorithm": "ppo_sil", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo_gru", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "btr", "reward_mode": "dist3d_ratchet", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "btr", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "btr", "reward_mode": "go_explore_plus_dist3d_plus_novelty", "spawn_mode": "go_explore_archive"},
        {"track": "unknown_route", "algorithm": "bbf_lite", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "qrdqn", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ga", "reward_mode": "dist3d_ratchet", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "es", "reward_mode": "dist3d_ratchet", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "world_model", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
    ]
    for s in specs:
        s["obs_mode"] = obs_mode
    return specs


def finalists_specs(obs_mode: str = "lidar") -> list[dict]:
    """15-arm Stage-2 finalist matrix (10 Track A + 5 Track B) for 3M-5M budgets."""
    specs = [
        # Track A — Known Route (10 arms: all 4 PPO rewards, all 3 spawns, all key learners)
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_potential", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "waypoint_discrete", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_continuous_ratchet", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_potential", "spawn_mode": "random_anchor"},
        {"track": "known_route", "algorithm": "ppo", "reward_mode": "route_potential", "spawn_mode": "reverse_curriculum"},
        {"track": "known_route", "algorithm": "ppo_gru", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "btr", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "qrdqn", "reward_mode": "mario64ds_rl_recipe", "spawn_mode": "full_start"},
        {"track": "known_route", "algorithm": "ga", "reward_mode": "smg_rl_recipe", "spawn_mode": "full_start"},
        # Track B — Unknown Route (5 arms: sparse control, dist3d+novelty, Go-Explore PPO & BTR, ES)
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "sparse_only", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "dist3d_plus_novelty", "spawn_mode": "full_start"},
        {"track": "unknown_route", "algorithm": "ppo", "reward_mode": "go_explore_plus_dist3d_plus_novelty", "spawn_mode": "go_explore_archive"},
        {"track": "unknown_route", "algorithm": "btr", "reward_mode": "go_explore_plus_dist3d_plus_novelty", "spawn_mode": "go_explore_archive"},
        {"track": "unknown_route", "algorithm": "es", "reward_mode": "dist3d_ratchet", "spawn_mode": "full_start"},
    ]
    for s in specs:
        s["obs_mode"] = obs_mode
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--track", choices=("track_a", "track_b", "both", "finalists"), default="both")
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--sequence", type=Path, default=Path("examples/sequences/sweet_sweet_scenario_1.json"))
    parser.add_argument("--obs", choices=("vector", "features", "avatar", "lidar", "pixels"), default="lidar")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--transitions", type=int, default=120_000)
    parser.add_argument("--eval-every", type=int, default=40_000)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--go-explore-limit", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--root-dir", type=Path, default=Path("runs"))
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--only-algorithms", nargs="+", choices=ALL_ALGORITHMS)
    parser.add_argument("--only-rewards", nargs="+")
    parser.add_argument("--force", action="store_true", help="Re-run cells even if already completed in SQLite")
    args = parser.parse_args()

    contract = InvariantRewardContract(
        goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0, step_cost=0.0, route_total_budget=25.0
    )

    specs = []
    if args.track == "finalists":
        specs.extend(finalists_specs(args.obs))
    if args.track in ("track_a", "both"):
        specs.extend(track_a_specs(args.obs))
    if args.track in ("track_b", "both"):
        specs.extend(track_b_specs(args.obs))
    if args.only_algorithms:
        wanted = set(args.only_algorithms)
        specs = [s for s in specs if s["algorithm"] in wanted]
    if args.only_rewards:
        wanted_r = set(args.only_rewards)
        specs = [s for s in specs if s["reward_mode"] in wanted_r]

    # Build reference route and exact moving-platform anchor snapshots ONCE and share across arms
    need_anchors = any(s["spawn_mode"] in ("random_anchor", "reverse_curriculum") for s in specs)
    print(f"Building reference route (anchors={need_anchors}) for {args.level} [{args.variant}]...", flush=True)
    route, anchors, goal_pos = build_reference_route_and_anchors(
        args.level,
        args.variant,
        args.sequence,
        spacing_m=2.5,
        corridor_radius_m=6.0,
        lookahead_m=12.0,
        lookbehind_m=4.0,
        num_anchors=12 if need_anchors else 0,
        capture_snapshots=need_anchors,
        gpu_sim=args.gpu,  # anchors are restored into the training batch
    )
    print(
        f"Reference route: {route.length:.1f} m, {route.num_waypoints} waypoints, {len(anchors)} snapshots.",
        flush=True,
    )

    db_path = args.root_dir / "experiments.db"
    from mario_rl.tracking import query_runs

    existing = {}
    if not args.force and db_path.is_file():
        for r in query_runs(db_path, study=args.study, status="completed"):
            k = (r["track"], r["algorithm"], r["reward_mode"], r["spawn_mode"], r["obs_mode"], int(r["seed"]))
            existing[k] = r
    results = []
    t_all = time.perf_counter()
    total_runs = len(specs) * len(args.seeds)
    run_idx = 0

    try:
        for spec in specs:
            for seed in args.seeds:
                run_idx += 1
                key = (spec["track"], spec["algorithm"], spec["reward_mode"], spec["spawn_mode"], spec["obs_mode"], int(seed))
                if key in existing:
                    print(
                        f"[{run_idx}/{total_runs}] SKIP (completed) {spec['track']} | {spec['algorithm']} | "
                        f"{spec['reward_mode']} | {spec['spawn_mode']} | seed={seed}",
                        flush=True,
                    )
                    results.append(existing[key]["summary"] or existing[key])
                    continue
                cfg = BenchmarkConfig(
                    track=spec["track"],
                    reward_mode=spec["reward_mode"],
                    spawn_mode=spec["spawn_mode"],
                    obs_mode=spec["obs_mode"],
                    variant=args.variant,
                    num_envs=args.num_envs,
                    gpu_sim=args.gpu,
                    go_explore_limit=args.go_explore_limit,
                    seed=seed,
                )
                t0 = time.perf_counter()
                print(
                    f"[{run_idx}/{total_runs}] {spec['track']} | {spec['algorithm']} | "
                    f"{spec['reward_mode']} | {spec['spawn_mode']} | seed={seed} ...",
                    flush=True,
                )
                out = run_benchmark_arm(
                    study=args.study,
                    level_path=str(args.level),
                    algorithm=spec["algorithm"],
                    config=cfg,
                    contract=contract,
                    route=route,
                    route_anchors=anchors if spec["track"] == "known_route" else [],
                    goal_pos=goal_pos,
                    total_transitions=args.transitions,
                    eval_every=args.eval_every,
                    eval_episodes=args.eval_episodes,
                    device=args.device,
                    root_dir=str(args.root_dir),
                    db_path=str(db_path),
                    tensorboard=not args.no_tensorboard,
                )
                fe = out["final_eval"] or {}
                dt = time.perf_counter() - t0
                print(
                    f"   -> done in {dt:.1f}s | succ={fe.get('successes', 0)}/{fe.get('episodes', 0)} "
                    f"| mean_route={fe.get('mean_route_progress', 0.0)*100:.1f}% "
                    f"| max_route={fe.get('max_route_progress', 0.0)*100:.1f}% "
                    f"| best_dist={fe.get('best_goal_dist_m', 0.0):.2f}m",
                    flush=True,
                )
                results.append(out)
    finally:
        for anc in anchors:
            anc["snapshot"].close()

    agg = aggregate_study(db_path, args.study, policy_mode="greedy")
    print("\n=== AGGREGATED RESULTS ===", flush=True)
    print(format_markdown_table(agg), flush=True)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "study": args.study,
            "level": str(args.level),
            "variant": args.variant,
            "obs_mode": args.obs,
            "seeds": args.seeds,
            "transitions_per_run": args.transitions,
            "eval_episodes": args.eval_episodes,
            "wall_seconds_total": round(time.perf_counter() - t_all, 2),
            "route_summary": {
                "length_m": round(route.length, 3),
                "num_waypoints": route.num_waypoints,
                "num_anchors": len(anchors),
            },
            "contract": {
                "goal_reward": contract.goal_reward,
                "damage_penalty": contract.damage_penalty,
                "death_penalty": contract.death_penalty,
                "step_cost": contract.step_cost,
                "route_total_budget": contract.route_total_budget,
            },
            "aggregated": agg,
            "runs": results,
        }
        args.report_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {args.report_out}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
