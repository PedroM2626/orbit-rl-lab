"""Matched 64x64 pixel benchmark on Sweet Sweet Galaxy: PPO (CNN) vs Official BTR (VIPTankz/BTR Impala-CNN).

Both algorithms share:
  - Identical level (`levels/sweet_sweet_original.json`, `scenario_1`), invariant reward contract
    (`death_penalty=0.0`, `damage_penalty=1.0`, `goal_reward=50.0`), and `waypoint_discrete` shaping
  - Identical 4x64x64 grayscale native-rendered observations (`obs_mode="pixels"`)
  - Matched gradient-sample budget (for `num_envs=64`: PPO 4 epochs = 4x env transitions;
    Official BTR `batch_size=256`, `rr=1`, `replay_period=64` = 4x env transitions)
  - 3 seeds (0, 1, 2), resumable via SQLite `runs/experiments.db`, saving `best.pt` and `final.pt`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.benchmark_suite import (
    BenchmarkConfig,
    InvariantRewardContract,
    build_reference_route_and_anchors,
)
from mario_rl.learners import run_benchmark_arm


def _already_completed(db_path: Path, study: str, algo: str, reward: str, spawn: str, seed: int) -> dict | None:
    if not db_path.is_file():
        return None
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            """
            SELECT run_id, run_dir, summary_json FROM runs
            WHERE study=? AND algorithm=? AND reward_mode=? AND spawn_mode=? AND obs_mode='pixels' AND seed=? AND status='completed'
            ORDER BY rowid DESC LIMIT 1
            """,
            (study, algo, reward, spawn, seed),
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    summary = json.loads(row["summary_json"]) if row["summary_json"] else {}
    return {
        "run_id": row["run_id"],
        "run_dir": row["run_dir"],
        "algorithm": algo,
        "reward_mode": reward,
        "spawn_mode": spawn,
        "seed": seed,
        **summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/sweet_sweet_original.json")
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--sequence", type=Path, default=ROOT / "examples/sequences/sweet_sweet_scenario_1.json")
    parser.add_argument("--study", default="sweet_sweet_pixels_ppo_vs_official_btr")
    parser.add_argument("--reward", default="waypoint_discrete")
    parser.add_argument("--spawn", default="full_start")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--transitions", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--pixel-size", type=int, default=64)
    parser.add_argument("--pixel-stack", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--db", type=Path, default=ROOT / "runs/experiments.db")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks/sweet_sweet_pixels_ppo_vs_official_btr_20261207.json",
    )
    args = parser.parse_args()

    route, anchors, goal_pos = build_reference_route_and_anchors(
        args.level,
        args.variant,
        args.sequence if args.sequence.is_file() else None,
        capture_snapshots=False,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)

    jobs = [(algo, seed) for algo in ("ppo", "official_btr") for seed in args.seeds]
    results = []
    t0 = time.perf_counter()

    for idx, (algo, seed) in enumerate(jobs, start=1):
        cached = _already_completed(args.db, args.study, algo, args.reward, args.spawn, seed)
        if cached is not None:
            print(f"[{idx}/{len(jobs)}] SKIP completed {algo} | pixels | s{seed}", flush=True)
            results.append(cached)
            continue

        cfg = BenchmarkConfig(
            track="known_route",
            reward_mode=args.reward,
            spawn_mode=args.spawn,
            obs_mode="pixels",
            pixel_size=args.pixel_size,
            pixel_stack=args.pixel_stack,
            variant=args.variant,
            num_envs=args.num_envs,
            seed=seed,
        )
        arm_t0 = time.perf_counter()
        print(
            f"[{idx}/{len(jobs)}] START {algo} | {args.reward} | {args.spawn} | pixels {args.pixel_stack}x{args.pixel_size}x{args.pixel_size} | s{seed} ({args.transitions:,} trans)",
            flush=True,
        )
        out = run_benchmark_arm(
            study=args.study,
            level_path=str(args.level),
            algorithm=algo,
            config=cfg,
            contract=contract,
            route=route,
            route_anchors=anchors,
            goal_pos=goal_pos,
            total_transitions=args.transitions,
            eval_every=args.eval_every,
            eval_episodes=args.eval_episodes,
            device=args.device,
            root_dir=str(ROOT / "runs"),
            db_path=str(args.db),
            tensorboard=True,
        )
        elapsed = time.perf_counter() - arm_t0
        fe = out.get("final_eval") or {}
        print(
            f"[{idx}/{len(jobs)}] DONE  {algo} | pixels | s{seed} in {elapsed:.1f}s | "
            f"final_greedy={fe.get('mean_route_progress', 0.0):.3f} succ={fe.get('successes', 0)}/{fe.get('episodes', 0)}",
            flush=True,
        )
        results.append(
            {
                "algorithm": algo,
                "reward_mode": args.reward,
                "spawn_mode": args.spawn,
                "obs_mode": "pixels",
                "seed": seed,
                **out,
            }
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "study": args.study,
                    "level": str(args.level.name),
                    "variant": args.variant,
                    "obs_mode": "pixels",
                    "pixel_shape": [args.pixel_stack, args.pixel_size, args.pixel_size],
                    "reward_mode": args.reward,
                    "spawn_mode": args.spawn,
                    "transitions_per_run": args.transitions,
                    "num_envs": args.num_envs,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "runs": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"ALL {len(results)}/{len(jobs)} PIXEL RUNS COMPLETED in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
