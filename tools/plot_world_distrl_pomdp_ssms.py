"""Generate publication-quality 4-panel figure summarizing:
  Panel A: Model-Based World Models -- FullDreamer vs FullTDMPC2 (MPPI & Prior-Only)
  Panel B: 5-Way Distributional RL -- IQN, QR-DQN, BTR (smg-rl/mario64ds-rl),
           BTR (Official VIPTankz), and Rainbow (C51)
  Panel C: Vector-POMDP 9-Way Memory & SSM Comparison (velocity & clock masked)
  Panel D: Vision-POMDP 9-Way Memory & Vision-SSM Comparison (64x64x3 RGB pixels)

Output: docs/media/fig_world_distrl_pomdp_ssms_20261220.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
OUT_PNG = ROOT / "docs" / "media" / "fig_world_distrl_pomdp_ssms_20261220.png"


def main() -> None:
    wm = json.loads((BENCH / "dreamer_vs_tdmpc2_20261220.json").read_text(encoding="utf-8"))
    drl = json.loads((BENCH / "distributional_rl_5way_20261220.json").read_text(encoding="utf-8"))
    pomdp = json.loads((BENCH / "pomdp_memory_vision_ssms_20261220.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)
    fig.suptitle(
        "Orbit RL Benchmark Suite — World Models, 5-Way Distributional RL (incl. BTR Variants), and 9-Way Vector/Vision POMDP SSMs\n"
        "Genuine SMG1 Sweet Sweet Galaxy (levels/sweet_sweet_original.json, compact21, 3 seeds each)",
        fontsize=12.0,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel A: FullDreamer vs FullTDMPC2
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    wm_order = [
        ("FullTDMPC2_PriorOnly", "FullTDMPC2\n(Prior-Only)", "#1f77b4"),
        ("FullTDMPC2_MPPI", "FullTDMPC2\n(MPPI Plan)", "#2ca02c"),
        ("FullDreamer", "FullDreamer\n(RSSM Imag.)", "#d62728"),
    ]
    x = np.arange(len(wm_order))
    means = [wm["methods"][k]["mean_progress_m"] for k, _, _ in wm_order]
    stds = [wm["methods"][k]["std_progress_m"] for k, _, _ in wm_order]
    peaks = [wm["methods"][k]["max_progress_m"] for k, _, _ in wm_order]
    lats = [wm["methods"][k]["mean_eval_ms_per_decision"] for k, _, _ in wm_order]
    colors = [c for _, _, c in wm_order]

    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.8, width=0.56)
    ax.scatter(x, peaks, marker="D", s=48, color="#111111", zorder=5, label="Best-seed peak (m)")
    for i, (m, s, p, lat) in enumerate(zip(means, stds, peaks, lats)):
        ax.text(i, max(m + s, p) + 0.8, f"{m:.2f}m\n(peak {p:.1f}m)\n{lat:.1f} ms/dec", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in wm_order])
    ax.set_ylabel("Goal Progress (m)")
    ax.set_ylim(0, 30.5)
    ax.set_title("A. Model-Based World Models (9,216 real steps/seed)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # ------------------------------------------------------------------
    # Panel B: 5-Way Distributional RL (QR-DQN, IQN, Rainbow, BTR Official, BTR smg-rl/mario64ds-rl)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    drl_order = [
        ("iqn", "IQN\n(Cosine)", "#1f77b4"),
        ("qrdqn", "QR-DQN\n(32 Quant.)", "#4c72b0"),
        ("btr_smg_ds", "BTR\n(smg-rl/DS)", "#2ca02c"),
        ("btr_official", "BTR\n(Official)", "#ff7f0e"),
        ("rainbow", "Rainbow\n(C51)", "#d62728"),
    ]
    x = np.arange(len(drl_order))
    means = [drl["algorithms"][k]["mean_progress_m"] for k, _, _ in drl_order]
    stds = [drl["algorithms"][k]["std_progress_m"] for k, _, _ in drl_order]
    peaks = [drl["algorithms"][k]["max_progress_m"] for k, _, _ in drl_order]
    qs = [drl["algorithms"][k]["mean_eval_max_q"] for k, _, _ in drl_order]
    colors = [c for _, _, c in drl_order]

    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.8, width=0.58)
    ax.scatter(x, peaks, marker="D", s=44, color="#111111", zorder=5, label="Best-seed peak (m)")
    for i, (m, s, p, qv) in enumerate(zip(means, stds, peaks, qs)):
        ax.text(i, max(m + s, p) + 0.7, f"{m:.2f}m\nQ={qv:+.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in drl_order])
    ax.set_ylabel("Goal Progress (m)")
    ax.set_ylim(0, 30.5)
    ax.set_title("B. 5-Way Distributional RL & BTR Variants (20,000 real steps/seed)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    # Color map by temporal family for Panels C and D
    family_colors = {
        "memoryless": "#7f7f7f",
        "framestack": "#8c564b",
        "lstm": "#1f77b4",
        "gru": "#17becf",
        "causal_transformer": "#ff7f0e",
        "rssm": "#9467bd",
        "mamba": "#2ca02c",
        "lru": "#2e8b57",
        "rwkv": "#008080",
    }
    pretty_vec = {
        "memoryless": "MLP (Memoryless)",
        "framestack": "FrameStack (k=4)",
        "lstm": "LSTM",
        "gru": "GRU",
        "causal_transformer": "Causal Transformer",
        "rssm": "RSSM (Belief+Aux)",
        "mamba": "Mamba (S6 SSM)",
        "lru": "S4D-LRU (SSM)",
        "rwkv": "RWKV / RetNet (SSM)",
    }
    pretty_vis = {
        "memoryless": "CNN (Memoryless)",
        "framestack": "CNN + FrameStack4",
        "lstm": "CNN + LSTM",
        "gru": "CNN + GRU",
        "causal_transformer": "CNN + Causal Transf.",
        "rssm": "CNN + RSSM",
        "mamba": "VisionMamba (S6)",
        "lru": "VisionLRU (S4D)",
        "rwkv": "VisionRWKV (SSM)",
    }

    # ------------------------------------------------------------------
    # Panel C: Vector-POMDP 9-Way Memory & SSMs
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    vec = pomdp["tracks"]["vector_pomdp"]
    vec_keys = sorted(vec.keys(), key=lambda k: vec[k]["mean_progress_m"])
    y = np.arange(len(vec_keys))
    v_means = [vec[k]["mean_progress_m"] for k in vec_keys]
    v_stds = [vec[k]["std_progress_m"] for k in vec_keys]
    v_peaks = [vec[k]["max_progress_m"] for k in vec_keys]
    v_cols = [family_colors[k] for k in vec_keys]

    ax.barh(y, v_means, xerr=v_stds, capsize=3, color=v_cols, alpha=0.88, edgecolor="#222222", linewidth=0.7, height=0.65)
    ax.scatter(v_peaks, y, marker="D", s=34, color="#111111", zorder=5, label="Peak (m)")
    for i, (m, s, p) in enumerate(zip(v_means, v_stds, v_peaks)):
        ax.text(max(m + s, p) + 0.35, i, f"{m:.2f}±{s:.2f}m", va="center", ha="left", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty_vec[k] for k in vec_keys])
    ax.set_xlabel("Goal Progress (m)")
    ax.set_xlim(0, 26.0)
    ax.set_title("C. Vector-POMDP (vel & clock masked, 32,768 steps/seed)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    # ------------------------------------------------------------------
    # Panel D: Vision-POMDP 9-Way Memory & Vision-SSMs (64x64x3 RGB)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    vis = pomdp["tracks"]["vision_pomdp_rgb"]
    vis_keys = sorted(vis.keys(), key=lambda k: vis[k]["mean_progress_m"])
    y = np.arange(len(vis_keys))
    i_means = [vis[k]["mean_progress_m"] for k in vis_keys]
    i_stds = [vis[k]["std_progress_m"] for k in vis_keys]
    i_peaks = [vis[k]["max_progress_m"] for k in vis_keys]
    i_cols = [family_colors[k] for k in vis_keys]

    ax.barh(y, i_means, xerr=i_stds, capsize=3, color=i_cols, alpha=0.88, edgecolor="#222222", linewidth=0.7, height=0.65)
    ax.scatter(i_peaks, y, marker="D", s=34, color="#111111", zorder=5, label="Peak (m)")
    for i, (m, s, p) in enumerate(zip(i_means, i_stds, i_peaks)):
        ax.text(max(m + s, p) + 0.35, i, f"{m:.2f}±{s:.2f}m", va="center", ha="left", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty_vis[k] for k in vis_keys])
    ax.set_xlabel("Goal Progress (m)")
    ax.set_xlim(0, 23.0)
    ax.set_title("D. Vision-POMDP (native 64x64x3 RGB pixels, 10,240 frames/seed)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    print(f"Saved figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
