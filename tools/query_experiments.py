"""Query, aggregate, and plot tracked RL experiments from SQLite (`runs/experiments.db`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.tracking import (
    aggregate_study,
    format_markdown_table,
    query_metric_series,
    query_runs,
)


def plot_study_curves(
    db_path: Path,
    study: str,
    out_path: Path,
    metric: str = "eval_greedy/mean_route_progress",
    group_by: str = "reward_mode",
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    runs = query_runs(db_path, study=study, status="completed")
    if not runs:
        return None
    grouped: dict[str, list[list[tuple[int, float]]]] = {}
    for run in runs:
        series = query_metric_series(db_path, run["run_id"], metric)
        if not series:
            continue
        label = f"{run['algorithm']} | {run['reward_mode']} | {run['spawn_mode']}"
        if group_by in run:
            label = f"{run['track']} | {run['algorithm']} | {run['reward_mode']} | {run['spawn_mode']}"
        grouped.setdefault(label, []).append([(s, v) for s, _, v in series])
    if not grouped:
        return None
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
    for label, runs_series in sorted(grouped.items()):
        steps = sorted({s for seq in runs_series for s, _ in seq})
        grid = np.array(
            [
                np.interp(
                    steps,
                    [s for s, _ in seq],
                    [v for _, v in seq],
                )
                for seq in runs_series
            ],
            dtype=np.float64,
        )
        mean = grid.mean(axis=0)
        std = grid.std(axis=0)
        ax.plot(steps, mean, label=f"{label} (n={len(runs_series)})", linewidth=1.8)
        if len(runs_series) > 1:
            ax.fill_between(steps, mean - std, mean + std, alpha=0.15)
    ax.set_title(f"{study} — {metric}")
    ax.set_xlabel("Real Simulator Transitions")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("runs/experiments.db"))
    parser.add_argument("--study", required=True)
    parser.add_argument("--policy-mode", default="greedy")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--plot-out", type=Path)
    parser.add_argument("--plot-metric", default="eval_greedy/mean_route_progress")
    args = parser.parse_args()

    rows = aggregate_study(args.db, args.study, policy_mode=args.policy_mode)
    md = format_markdown_table(rows)
    print(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.plot_out:
        saved = plot_study_curves(args.db, args.study, args.plot_out, metric=args.plot_metric)
        if saved:
            print(f"Saved plot: {saved}")


if __name__ == "__main__":
    raise SystemExit(main())
