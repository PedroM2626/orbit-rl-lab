"""Run fair 3M controlled comparisons on Sweet Sweet Galaxy fixing two protocol issues:

1. BTR / official_btr gradient-sample parity with PPO (batch=256, replay_ratio=1/64
   at num_envs=64 => 12.0M gradient samples in 3M transitions, gamma=0.997, buffer=1M).
2. Fair spawn regime comparison using the 3-seed #1 reward (`waypoint_discrete`) and
   fixed `ReverseAnchorCurriculum` (25% canonical `full_start` from step 0, threshold=0.35).

All runs compare directly against the existing 3-seed baseline:
  `ppo | waypoint_discrete | full_start` (59.2 +/- 6.2% best.pt greedy).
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


FAIR_CONTROL_ARMS = [
    # 1. Fair spawn controls on `waypoint_discrete` (3 seeds each)
    ("known_route", "ppo", "waypoint_discrete", "random_anchor", (0, 1, 2)),
    ("known_route", "ppo", "waypoint_discrete", "reverse_curriculum", (0, 1, 2)),
    # 2. Fair gradient-budget BTR controls on `waypoint_discrete` (3 seeds each)
    ("known_route", "btr", "waypoint_discrete", "full_start", (0, 1, 2)),
    ("known_route", "official_btr", "waypoint_discrete", "full_start", (0, 1, 2)),
]


def _already_completed(db_path: Path, study: str, track: str, algo: str, reward: str, spawn: str, seed: int) -> dict | None:
    if not db_path.is_file():
        return None
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            """
            SELECT run_id, run_dir, summary_json FROM runs
            WHERE study=? AND track=? AND algorithm=? AND reward_mode=? AND spawn_mode=? AND seed=? AND status='completed'
            ORDER BY rowid DESC LIMIT 1
            """,
            (study, track, algo, reward, spawn, seed),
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
    parser.add_argument("--study", default="sweet_sweet_fair_controls_3m")
    parser.add_argument("--obs", default="lidar", choices=("vector", "lidar", "pixels"))
    parser.add_argument("--transitions", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=250_000)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--db", type=Path, default=ROOT / "runs/experiments.db")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks/sweet_sweet_fair_controls_3m_20261206.json",
    )
    args = parser.parse_args()

    route, anchors, goal_pos = build_reference_route_and_anchors(
        args.level,
        args.variant,
        args.sequence if args.sequence.is_file() else None,
        capture_snapshots=True,
    )
    contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)

    jobs = [
        (track, algo, reward, spawn, seed)
        for track, algo, reward, spawn, seeds in FAIR_CONTROL_ARMS
        for seed in seeds
    ]
    results = []
    t0 = time.perf_counter()

    for idx, (track, algo, reward, spawn, seed) in enumerate(jobs, start=1):
        cached = _already_completed(args.db, args.study, track, algo, reward, spawn, seed)
        if cached is not None:
            print(
                f"[{idx}/{len(jobs)}] SKIP completed {algo} | {reward} | {spawn} | s{seed}",
                flush=True,
            )
            results.append(cached)
            continue

        cfg = BenchmarkConfig(
            track=track,
            reward_mode=reward,
            spawn_mode=spawn,
            obs_mode=args.obs,
            variant=args.variant,
            num_envs=args.num_envs,
            seed=seed,
        )
        arm_t0 = time.perf_counter()
        print(
            f"[{idx}/{len(jobs)}] START {algo} | {reward} | {spawn} | s{seed} ({args.transitions:,} trans)",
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
            f"[{idx}/{len(jobs)}] DONE  {algo} | {reward} | {spawn} | s{seed} "
            f"in {elapsed:.1f}s | final_greedy={fe.get('mean_route_progress', 0.0):.3f} "
            f"succ={fe.get('successes', 0)}/{fe.get('episodes', 0)}",
            flush=True,
        )
        results.append(
            {
                "algorithm": algo,
                "reward_mode": reward,
                "spawn_mode": spawn,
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
                    "obs_mode": args.obs,
                    "transitions_per_run": args.transitions,
                    "num_envs": args.num_envs,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "runs": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "study": args.study,
                "level": str(args.level.name),
                "variant": args.variant,
                "obs_mode": args.obs,
                "transitions_per_run": args.transitions,
                "num_envs": args.num_envs,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "runs": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"ALL {len(results)}/{len(jobs)} FAIR CONTROL RUNS COMPLETED in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
