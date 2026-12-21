"""Plot multi-course learning curves and final summaries from `benchmark_scaled_gpu_1m_10m.py`.

Reads any JSON report produced by `tools/benchmark_scaled_gpu_1m_10m.py` and
renders a publication-ready figure with:
  - Top row: Goal progress (m) vs. environment transitions (mean ± std across seeds)
    for every course in the report.
  - Bottom row: Final progress bar charts (with peak markers & throughput in k steps/s).

Example:
    python tools/plot_scaled_gpu_1m_10m.py `
        --in benchmarks/scaled_gpu_1m_twisty_center.json `
        --out docs/media/fig_scaled_gpu_1m_twisty_center.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALGO_COLORS: Dict[str, str] = {
    "mlp": "#7f7f7f",
    "gnn": "#1f77b4",
    "egnn": "#003f5c",
    "gru": "#17becf",
    "rssm": "#9467bd",
    "mamba": "#2ca02c",
    "lru": "#2e8b57",
    "rwkv": "#008080",
    "qrdqn": "#4c72b0",
    "iqn": "#e377c2",
    "rainbow": "#8c564b",
    "btr_smg_ds": "#d62728",
    "btr_official": "#ff7f0e",
}

ALGO_LABELS: Dict[str, str] = {
    "mlp": "MLP",
    "gnn": "GNN (MPNN)",
    "egnn": "E(3)-EGNN",
    "gru": "GRU",
    "rssm": "RSSM (Belief)",
    "mamba": "Mamba (S6)",
    "lru": "S4D-LRU",
    "rwkv": "RWKV / RetNet",
    "qrdqn": "QR-DQN",
    "iqn": "IQN (Cosine)",
    "rainbow": "Rainbow (C51)",
    "btr_smg_ds": "BTR (smg-rl/DS)",
    "btr_official": "BTR (Official)",
}


def plot_report(in_path: Path, out_path: Path) -> None:
    report = json.loads(in_path.read_text(encoding="utf-8"))
    courses = list(report.get("courses", {}).keys())
    if not courses:
        raise ValueError(f"No courses found in {in_path}")

    n_cols = len(courses)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(2, n_cols, figsize=(6.8 * n_cols, 8.8), squeeze=False, constrained_layout=True)
    steps_k = report.get("steps_per_seed", 0)
    pomdp_tag = " [POMDP Masked]" if report.get("pomdp_mask") else ""
    fig.suptitle(
        f"Scaled Multi-Paradigm GPU Benchmark ({steps_k:,} transitions/seed{pomdp_tag})",
        fontsize=12.0,
        fontweight="bold",
    )

    for col, ckey in enumerate(courses):
        cdata = report["courses"][ckey]
        algos = cdata.get("algorithms", {})

        # Top panel: learning curves
        ax_top = axes[0, col]
        for algo, adata in algos.items():
            seeds = adata.get("seeds", {})
            curves = [s.get("learning_curve", []) for s in seeds.values() if s.get("learning_curve")]
            if not curves:
                continue
            min_len = min(len(c) for c in curves)
            xs = np.array([curves[0][i]["steps"] for i in range(min_len)], dtype=np.float64)
            ys = np.array([[c[i]["mean_progress_m"] for i in range(min_len)] for c in curves], dtype=np.float64)
            mean_y = ys.mean(axis=0)
            std_y = ys.std(axis=0)
            color = ALGO_COLORS.get(algo, "#333333")
            label = ALGO_LABELS.get(algo, algo)
            ax_top.plot(xs / 1e6, mean_y, marker="o", linewidth=1.8, markersize=4.5, color=color, label=label)
            if len(curves) > 1:
                ax_top.fill_between(xs / 1e6, np.maximum(0.0, mean_y - std_y), mean_y + std_y, color=color, alpha=0.14)
        level_name = Path(cdata.get("level", "")).name
        ax_top.set_title(f"{ckey.upper()} — Learning Curve ({level_name})")
        ax_top.set_xlabel("Environment Transitions (Millions)")
        ax_top.set_ylabel("Frozen Eval Goal Progress (m)")
        ax_top.grid(True, linestyle="--", alpha=0.35)
        ax_top.legend(loc="best", fontsize=7.8, frameon=True, ncol=2)

        # Bottom panel: final progress bar chart sorted by mean
        ax_bot = axes[1, col]
        keys = sorted(algos.keys(), key=lambda k: algos[k]["mean_progress_m"])
        y = np.arange(len(keys))
        means = [algos[k]["mean_progress_m"] for k in keys]
        stds = [algos[k]["std_progress_m"] for k in keys]
        peaks = [algos[k]["max_progress_m"] for k in keys]
        sps = [algos[k]["mean_steps_per_sec"] / 1e3 for k in keys]
        cols = [ALGO_COLORS.get(k, "#444444") for k in keys]

        ax_bot.barh(y, means, xerr=stds, capsize=3, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.7, height=0.62)
        ax_bot.scatter(peaks, y, marker="D", s=34, color="#111111", zorder=5, label="Peak (m)")
        max_x = max([m + s for m, s in zip(means, stds)] + peaks + [1.0])
        for i, (m, s, p, kps) in enumerate(zip(means, stds, peaks, sps)):
            ax_bot.text(max(m + s, p) + max_x * 0.02, i, f"{m:.1f}±{s:.1f}m ({kps:.1f}k/s)", va="center", ha="left", fontsize=7.8)
        ax_bot.set_yticks(y)
        ax_bot.set_yticklabels([ALGO_LABELS.get(k, k) for k in keys])
        ax_bot.set_xlabel("Final Frozen Eval Goal Progress (m)")
        ax_bot.set_xlim(0, max_x * 1.32)
        ax_bot.set_title(f"{ckey.upper()} — Final Progress & Throughput")
        ax_bot.grid(axis="x", linestyle="--", alpha=0.35)
        ax_bot.legend(loc="lower right", fontsize=8, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved figure -> {out_path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Plot 1M-10M scaled GPU benchmark JSON.")
    p.add_argument("--in", dest="in_path", required=True, help="Input JSON path.")
    p.add_argument("--out", dest="out_path", required=True, help="Output PNG path.")
    args = p.parse_args(argv)
    plot_report(Path(args.in_path), Path(args.out_path))


if __name__ == "__main__":
    main()
