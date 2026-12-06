"""Replicate Sweet Sweet finalists using the completed frozen evaluations."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from run_benchmark_matrix import finalists_specs  # noqa: E402

SETTINGS = ("track", "algorithm", "reward_mode", "spawn_mode", "obs_mode")
STUDY = "sweet_sweet_finalist_replication"


def key(row):
    return tuple(row[field] for field in SETTINGS)


def score(row):
    evaluation = row["final_eval"]
    return (
        evaluation["successes"] / evaluation["episodes"],
        evaluation["clean_successes"] / evaluation["episodes"],
        evaluation["mean_route_progress"],
        -evaluation["mean_best_goal_dist_m"],
    )


def completed_row(row):
    # Fresh matrix runs include a run directory and metrics, while resumed
    # matrices may already embed the complete tracker summary.
    if "status" in row:
        return row
    summary = json.loads((Path(row["run_dir"]) / "summary.json").read_text(encoding="utf-8"))
    if summary["run_id"] != row["run_id"] or summary["final_eval"] != row["final_eval"]:
        raise ValueError(f"Run summary differs from the matrix report for {row['run_id']}")
    return summary


def select(report):
    expected = {key(row) for row in finalists_specs("lidar")}
    runs = [completed_row(row) for row in report["runs"]]
    if (report["variant"] != "scenario_1" or report["seeds"] != [0]
            or report["obs_mode"] != "lidar" or report["transitions_per_run"] != 3_000_000
            or report["eval_episodes"] != 16 or len(runs) != len(expected)
            or {key(row) for row in runs} != expected
            or any(row.get("status") != "completed" or row["seed"] != 0
                   or row["final_eval"]["episodes"] != 16 for row in runs)):
        raise ValueError("The complete 15-arm Sweet Sweet seed 0 report is required")
    selected = sorted(runs, key=lambda row: (score(row), key(row)), reverse=True)[:3]
    plans = [{"settings": {field: row[field] for field in SETTINGS}, "seeds": [1, 2],
              "seed_0_frozen_greedy_evaluation": row["final_eval"]} for row in selected]
    plans.append({"settings": {"track": "known_route", "algorithm": "btr", "reward_mode": "mario64ds_rl_recipe",
                               "spawn_mode": "full_start", "obs_mode": "lidar"}, "seeds": [0, 1, 2]})
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--include-official-btr", action="store_true")
    args = parser.parse_args()
    if args.train and (args.output is None or args.output.exists()):
        parser.error("--train requires a new --output path")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    plans = select(report)
    if args.include_official_btr:
        plans.append({"settings": {"track": "known_route", "algorithm": "official_btr", "reward_mode": "smg_rl_recipe",
                                   "spawn_mode": "full_start", "obs_mode": "lidar"}, "seeds": [0, 1, 2]})
    print(json.dumps(plans, indent=2), flush=True)
    if not args.train:
        return

    from mario_rl.benchmark_suite import BenchmarkConfig, InvariantRewardContract, build_reference_route_and_anchors
    from mario_rl.learners import run_benchmark_arm
    from mario_rl.tracking import atomic_json, query_runs

    root = ROOT / "runs"
    db = root / "experiments.db"
    completed = {(key(row), row["seed"]): row["summary"]
                 for row in query_runs(db, study=STUDY, status="completed")}
    level = ROOT / "levels/sweet_sweet_original.json"
    seq = ROOT / "examples/sequences/sweet_sweet_scenario_1.json"
    need_anchors = any(plan["settings"]["spawn_mode"] in ("random_anchor", "reverse_curriculum") for plan in plans)
    route, anchors, goal = build_reference_route_and_anchors(
        level, "scenario_1", seq, capture_snapshots=need_anchors,
    )
    results = []
    try:
        for plan in plans:
            spec = plan["settings"]
            for seed in plan["seeds"]:
                result = completed.get((key(spec), seed))
                if result is None:
                    cfg = BenchmarkConfig(
                        track=spec["track"], reward_mode=spec["reward_mode"], spawn_mode=spec["spawn_mode"],
                        obs_mode=spec["obs_mode"], variant="scenario_1", num_envs=64, seed=seed,
                    )
                    result = completed_row(run_benchmark_arm(
                        study=STUDY, level_path=str(level), algorithm=spec["algorithm"], config=cfg,
                        contract=InvariantRewardContract(), route=route, goal_pos=goal,
                        route_anchors=anchors if spec["track"] == "known_route" else [],
                        total_transitions=3_000_000, eval_every=250_000, eval_episodes=16,
                        device="cuda", root_dir=str(root), db_path=str(db),
                    ))
                results.append(result)
    finally:
        for anchor in anchors:
            anchor["snapshot"].close()
    atomic_json(args.output, {"study": STUDY, "source_report": args.report.name, "plan": plans, "runs": results})


if __name__ == "__main__":
    main()
