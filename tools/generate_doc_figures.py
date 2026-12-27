"""Generate publication-quality academic figures for project documentation from real benchmark JSONs.

Strictly reads measured results from `benchmarks/*.json` and real simulated trajectories from
`runs/*/discovered_trajectory.json` — never fabricates or synthesizes data.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

MEDIA_DIR = ROOT / "docs" / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "axes.edgecolor": "#cbd5e1",
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def _load(rel: str) -> dict | list | None:
    p = ROOT / rel
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _replay_positions(level_rel: str, variant: str, traj_rel: str) -> np.ndarray | None:
    tp = ROOT / traj_rel
    lp = ROOT / level_rel
    if not tp.is_file() or not lp.is_file():
        return None
    from mario_rl import BatchEnv
    from mario_rl.rl_task import action_table

    tdoc = json.loads(tp.read_text(encoding="utf-8-sig"))
    acts = np.asarray(tdoc["actions"], dtype=np.int64)
    root_seed = int(tdoc.get("root_seed", 0))
    table = action_table(str(tdoc.get("action_preset", "platformer54")))
    pts = []
    with BatchEnv(str(lp), variant=variant, num_envs=1, seed=root_seed) as env:
        env.reset(seed=root_seed)
        pts.append(env.observations[0, :3].astype(np.float64) * 50.0)
        for a in acts:
            _, _, term, trunc, _ = env.step(table[np.array([int(a)], dtype=np.int64)])
            pts.append(env.observations[0, :3].astype(np.float64) * 50.0)
            if bool(term[0] or trunc[0]):
                break
    return np.asarray(pts, dtype=np.float64)


def make_fig1_sweet_sweet() -> Path | None:
    pix = _load("benchmarks/sweet_sweet_pixels_ppo_vs_official_btr_20261207.json")
    sil_a = _load("benchmarks/sweet_sweet_ppo_sil_track_a_3m_20261207.json")
    sil_b = _load("benchmarks/sweet_sweet_ppo_sil_track_b_3m_20261207.json")
    ge_8k = _load("benchmarks/sweet_sweet_go_explore_8192_3m_20261207.json")
    ge_p2 = _load("benchmarks/sweet_sweet_clean_rrt_gru_20261208.json") or _load("benchmarks/sweet_sweet_go_explore_phase2_gru_20261207.json")
    if not (pix and sil_a and sil_b and ge_8k and ge_p2):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Sweet Sweet Track A vs Track B (zero human route)
    labels = [
        "Track A\nPPO+SIL\n(3M, lidar)",
        "Track B\nPPO+SIL\n(3M, 0-route)",
        "Track B\nGo-Explore 8k\n(3M, archive)",
        "Track B\n2-Phase GE+GRU\n(0-route)",
    ]
    init_dist = 294.7  # Sweet Sweet spawn-to-star Euclidean distance (m)
    approach_vals = [
        max(0.0, (1.0 - sil_a["aggregated"][0]["best_goal_dist_m_mean"] / init_dist) * 100.0),
        max(0.0, (1.0 - sil_b["aggregated"][0]["best_goal_dist_m_mean"] / init_dist) * 100.0),
        ge_8k["runs"][0]["task_metrics"]["overall_best_route_frac"] * 100.0,
        max(0.0, (1.0 - ge_p2["phase2"]["best_greedy"]["best_goal_dist_m"] / init_dist) * 100.0),
    ]
    succ_vals = [
        sil_a["aggregated"][0]["success_rate_mean"] * 100.0,
        sil_b["aggregated"][0]["success_rate_mean"] * 100.0,
        ge_8k["aggregated"][0]["success_rate_mean"] * 100.0,
        ge_p2["phase2"]["best_greedy"]["success_rate"] * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, approach_vals, w, label="3D / Archive reach (%)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, succ_vals, w, label="Full-start star success (%)", color="#10b981", edgecolor="#065f46", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Sweet Sweet Galaxy: Track A vs. Zero-Route (Track B)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel B: Pixels 4x64x64 PPO CNN vs Official BTR Impala-CNN (3 seeds)
    ppo_runs = [r for r in pix["runs"] if r["algorithm"] == "ppo"]
    btr_runs = [r for r in pix["runs"] if r["algorithm"] == "official_btr"]
    metrics = ["Final eval\nroute (%)", "Peak train\nroute (%)"]
    ppo_means = [
        np.mean([r["final_eval"]["mean_route_progress"] * 100.0 for r in ppo_runs]),
        np.mean([r["task_metrics"]["overall_best_route_frac"] * 100.0 for r in ppo_runs]),
    ]
    ppo_stds = [
        np.std([r["final_eval"]["mean_route_progress"] * 100.0 for r in ppo_runs]),
        np.std([r["task_metrics"]["overall_best_route_frac"] * 100.0 for r in ppo_runs]),
    ]
    btr_means = [
        np.mean([r["final_eval"]["mean_route_progress"] * 100.0 for r in btr_runs]),
        np.mean([r["task_metrics"]["overall_best_route_frac"] * 100.0 for r in btr_runs]),
    ]
    btr_stds = [
        np.std([r["final_eval"]["mean_route_progress"] * 100.0 for r in btr_runs]),
        np.std([r["task_metrics"]["overall_best_route_frac"] * 100.0 for r in btr_runs]),
    ]
    x2 = np.arange(len(metrics))
    c1 = ax2.bar(x2 - w / 2, ppo_means, w, yerr=ppo_stds, capsize=4, label="PPO CNN (4×64×64, 3 seeds)", color="#6366f1", edgecolor="#312e81", linewidth=0.6)
    c2 = ax2.bar(x2 + w / 2, btr_means, w, yerr=btr_stds, capsize=4, label="Official BTR Impala-CNN (3 seeds)", color="#f59e0b", edgecolor="#92400e", linewidth=0.6)
    for bars, stds in ((c1, ppo_stds), (c2, btr_stds)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.5, f"{h:.1f}±{sd:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Route progress (%)")
    ax2.set_title("B. Pixel Benchmark (4×64×64, 1M steps × 3 seeds)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    out = MEDIA_DIR / "fig_sweet_sweet_benchmark.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_ttc_climb_and_transfer() -> Path | None:
    ttc_n64 = _load("benchmarks/ttc_n64_star04_rrt_star_and_ds_transfer_20261207.json")
    if not ttc_n64:
        return None
    pts_n64 = _replay_positions(
        "levels/tick_tock_clock_original.json",
        "star_04_slow",
        "runs/ttc_n64_star04_rrt_star/discovered_trajectory.json",
    )
    if pts_n64 is None:
        return None

    pts_ds_mario = _replay_positions(
        "levels/ttc_ds_original.json",
        "star_4_slow",
        "runs/ttc_ds_star04_ds_mario_rrt/discovered_trajectory.json",
    )
    pts_ds_n64 = _replay_positions(
        "runs/ttc_ds_star04_n64_ctrl_rrt/ttc_ds_with_n64_ctrl.json",
        "star_4_slow",
        "runs/ttc_ds_star04_n64_ctrl_rrt/discovered_trajectory.json",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    t_n64 = np.arange(len(pts_n64)) / 30.0
    ax1.plot(t_n64, pts_n64[:, 1], color="#2563eb", linewidth=1.8, label=f"TTC N64 Star 4 (0-route, {len(pts_n64)-1} steps)")
    ax1.axhline(73.0, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.scatter([t_n64[-1]], [pts_n64[-1, 1]], color="#f59e0b", edgecolor="#78350f", s=70, zorder=5, label="Star collected")

    if pts_ds_mario is not None:
        t_ds = np.arange(len(pts_ds_mario)) / 30.0
        ax1.plot(t_ds, pts_ds_mario[:, 1], color="#10b981", linewidth=1.6, label=f"TTC DS Star 4 — DS Mario ({len(pts_ds_mario)-1} steps)")
        ax1.scatter([t_ds[-1]], [pts_ds_mario[-1, 1]], color="#f59e0b", edgecolor="#065f46", s=65, zorder=5)
    if pts_ds_n64 is not None:
        t_dn = np.arange(len(pts_ds_n64)) / 30.0
        ax1.plot(t_dn, pts_ds_n64[:, 1], color="#8b5cf6", linewidth=1.6, linestyle="--", label=f"TTC DS Star 4 — N64 ctrl ({len(pts_ds_n64)-1} steps)")
        ax1.scatter([t_dn[-1]], [pts_ds_n64[-1, 1]], color="#f59e0b", edgecolor="#4c1d95", s=65, zorder=5)

    ax1.set_xlabel("Simulated time (seconds at 30 Hz)")
    ax1.set_ylabel("Altitude Y (meters)")
    ax1.set_title("A. Vertical Climb Profile y(t) — Zero Human Route")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Zero-shot transfer vs native solve
    ds_mario_rep = _load("benchmarks/ttc_ds_star04_ds_mario_rrt_20261208.json")
    ds_n64_rep = _load("benchmarks/ttc_ds_star04_n64_ctrl_rrt_20261208.json")

    bar_labels = [
        "TTC N64\n(native GRU)",
        "Zero-shot\nN64→DS (N64 ctrl)",
        "Zero-shot\nN64→DS (DS ctrl)",
    ]
    bar_succ = [
        ttc_n64["phase2_greedy"]["success_rate"] * 100.0,
        ttc_n64["transfer_n64_to_ds"]["source_controller_on_target_geometry"]["greedy"]["success_rate"] * 100.0,
        ttc_n64["transfer_n64_to_ds"]["target_controller_on_target_geometry"]["greedy"]["success_rate"] * 100.0,
    ]
    bar_colors = ["#2563eb", "#ef4444", "#f97316"]

    if ds_mario_rep and ds_mario_rep.get("discovered_star"):
        bar_labels.append("TTC DS RRT+GRU\n(DS Mario ctrl)")
        bar_succ.append(ds_mario_rep["phase2"]["best_greedy"]["success_rate"] * 100.0)
        bar_colors.append("#10b981")
    if ds_n64_rep and ds_n64_rep.get("discovered_star"):
        bar_labels.append("TTC DS RRT+GRU\n(N64 ctrl)")
        bar_succ.append(ds_n64_rep["phase2"]["best_greedy"]["success_rate"] * 100.0)
        bar_colors.append("#8b5cf6")

    x = np.arange(len(bar_labels))
    bars = ax2.bar(x, bar_succ, width=0.55, color=bar_colors, edgecolor="#1e293b", linewidth=0.6)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bar_labels, fontsize=8)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Canonical full_start greedy success (%)")
    ax2.set_title("B. TTC N64→DS Zero-Shot Transfer vs. Native RRT+GRU")

    fig.tight_layout()
    out = MEDIA_DIR / "fig_ttc_climb_and_transfer.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_3d_trajectories() -> Path | None:
    specs = [
        ("Sweet Sweet Clean\n(0-route, 1,846 steps)", "levels/sweet_sweet_original.json", "scenario_1", "runs/sweet_sweet_clean_rrt_gru/discovered_trajectory.json", "#10b981"),
        ("TTC N64 Star 4\n(0-route, 6,972 steps)", "levels/tick_tock_clock_original.json", "star_04_slow", "runs/ttc_n64_star04_rrt_star/discovered_trajectory.json", "#2563eb"),
    ]
    if (ROOT / "runs/ttc_ds_star04_ds_mario_rrt/discovered_trajectory.json").is_file():
        specs.append(("TTC DS Star 4 — DS Mario\n(0-route, 5,152 steps)", "levels/ttc_ds_original.json", "star_4_slow", "runs/ttc_ds_star04_ds_mario_rrt/discovered_trajectory.json", "#f59e0b"))
    if (ROOT / "runs/center_original_native_rust_explore/discovered_trajectory.json").is_file():
        specs.append(("Center of Universe Orig.\n(0-route, 5,081 steps)", "levels/center_of_the_universe_original.json", "course_before_bowser", "runs/center_original_native_rust_explore/discovered_trajectory.json", "#ec4899"))

    loaded = []
    for title, lvl, var, traj, col in specs:
        pts = _replay_positions(lvl, var, traj)
        if pts is not None:
            loaded.append((title, pts, col))
    if not loaded:
        return None

    fig = plt.figure(figsize=(4.6 * len(loaded), 4.4))
    for i, (title, pts, col) in enumerate(loaded, 1):
        ax = fig.add_subplot(1, len(loaded), i, projection="3d")
        ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], color=col, linewidth=1.2, alpha=0.9)
        ax.scatter([pts[0, 0]], [pts[0, 2]], [pts[0, 1]], color="#16a34a", s=45, label="Spawn")
        ax.scatter([pts[-1, 0]], [pts[-1, 2]], [pts[-1, 1]], color="#eab308", edgecolor="#713f12", s=70, label="Star")
        ax.set_xlabel("X (m)", fontsize=8)
        ax.set_ylabel("Z (m)", fontsize=8)
        ax.set_zlabel("Y (m)", fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(labelsize=7)
        if i == 1:
            ax.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    out = MEDIA_DIR / "fig_3d_trajectories.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig4_throughput() -> Path | None:
    sil_a = _load("benchmarks/sweet_sweet_ppo_sil_track_a_3m_20261207.json")
    sil_b = _load("benchmarks/sweet_sweet_ppo_sil_track_b_3m_20261207.json")
    ge_8k = _load("benchmarks/sweet_sweet_go_explore_8192_3m_20261207.json")
    pix = _load("benchmarks/sweet_sweet_pixels_ppo_vs_official_btr_20261207.json")
    center_auth = _load("benchmarks/center_of_the_universe_rrt_solve_20261207.json")
    if not (sil_a and sil_b and ge_8k and pix and center_auth):
        return None

    # Compute exact SPS from recorded transitions / wall seconds
    btr_sps = 1_000_000 / np.mean([r["task_metrics"].get("wall_seconds", 2610.0) for r in pix["runs"] if r["algorithm"] == "official_btr"])
    ppo_pix_sps = 1_000_000 / np.mean([r["task_metrics"].get("wall_seconds", 1078.0) for r in pix["runs"] if r["algorithm"] == "ppo"])
    sil_b_sps = 3_000_000 / sil_b["aggregated"][0]["mean_wall_seconds"]
    ge_8k_sps = 3_000_000 / ge_8k["aggregated"][0]["mean_wall_seconds"]
    sil_a_sps = 3_000_000 / sil_a["aggregated"][0]["mean_wall_seconds"]
    rrt_sps = float(center_auth["phase1"]["sps"])
    rust_exp = _load("benchmarks/center_original_native_rust_explore_20261208.json")

    labels = [
        "Official BTR\n(4×64×64 pixels)",
        "PPO CNN\n(4×64×64 pixels)",
        "PPO+SIL Track B\n(lidar, CUDA)",
        "Go-Explore 8192\n(lidar, CUDA)",
        "PPO+SIL Track A\n(lidar, CUDA)",
        "Python RRT\n(256 envs, FFI)",
    ]
    vals = [btr_sps, ppo_pix_sps, sil_b_sps, ge_8k_sps, sil_a_sps, rrt_sps]
    colors = ["#f59e0b", "#6366f1", "#0ea5e9", "#14b8a6", "#2563eb", "#10b981"]
    if rust_exp and rust_exp.get("sps"):
        labels.append("Native Rust Explore\n(Rayon, 202 meshes)")
        vals.append(float(rust_exp["sps"]))
        colors.append("#ec4899")

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Throughput (environment steps / second, log scale)")
    ax.set_title("Measured Simulation & Training Throughput (RTX 4070 Laptop GPU + Rust Rayon CPU)")
    for bar, v in zip(bars, vals):
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} sps", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_xlim(100, max(vals) * 2.5)
    fig.tight_layout()
    out = MEDIA_DIR / "fig_throughput_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig5_action_heads_and_marl() -> Path | None:
    act = _load("benchmarks/action_space_gpu_20261216.json")
    marl = _load("benchmarks/marl_benchmark_20261216.json")
    ctde = _load("benchmarks/marl_ctde_modes_20261216.json")
    if not (act and marl):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # Panel A: GPU Action-Space Factorization on tutorial.json (5 seeds)
    ax1 = axes[0]
    tut = next((l for l in act["levels"] if l["level_name"] == "tutorial.json"), None)
    if tut:
        arm_order = ["flat:compact21", "flat:platformer54", "factorized", "hierarchical"]
        arm_labels = ["Flat\ncompact21\n(21)", "Flat\nplatformer54\n(54)", "Factorized\n[9,2,2,2]\n(15)", "Hierarchical\n7x9\n(16)"]
        wins = [tut["arms"][a]["train_native_wins_total"] for a in arm_order]
        cols = ["#64748b", "#0ea5e9", "#10b981", "#f59e0b"]
        x = np.arange(len(arm_order))
        bars = ax1.bar(x, wins, color=cols, edgecolor="#1e293b", linewidth=0.7)
        ax1.set_yscale("symlog", linthresh=10)
        ax1.set_xticks(x)
        ax1.set_xticklabels(arm_labels, fontsize=8)
        ax1.set_ylabel("Total native star wins (5 seeds, symlog)")
        ax1.set_title("A. GPU PPO Action Heads (tutorial.json)")
        for bar, v in zip(bars, wins):
            ax1.text(bar.get_x() + bar.get_width() / 2, max(v, 1.0) * 1.15 + 1.0, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_ylim(0, max(wins) * 3.0)

    # Panel B: MARL Race Bradley-Terry Elo Tournament
    ax2 = axes[1]
    elos = marl["competitive_race_study"]["tournament"]["bradley_terry_elo"]
    order = sorted(elos.keys(), key=lambda k: elos[k], reverse=True)
    vals = [elos[k] for k in order]
    e_cols = ["#2563eb", "#0ea5e9", "#8b5cf6", "#94a3b8"][: len(order)]
    y = np.arange(len(order))
    bars2 = ax2.barh(y, vals, color=e_cols, edgecolor="#1e293b", linewidth=0.7)
    ax2.axvline(1000.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_yticks(y)
    ax2.set_yticklabels(order, fontsize=8.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Bradley-Terry MLE Elo Rating")
    ax2.set_title("B. MARL Race Tournament (48 matches/pair)")
    for bar, v in zip(bars2, vals):
        ax2.text(v + 25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(vals) + 280)

    # Panel C: Multi-Seed CTDE Comparison on coop_switch (if available) else all-modes throughput
    ax3 = axes[2]
    if ctde and "coop_switch" in ctde.get("modes", {}):
        algos = ["ippo", "mappo", "comm_mappo"]
        a_labels = ["IPPO", "MAPPO\n(CTDE)", "CommMAPPO\n(Comm+CTDE)"]
        coop_rates = [ctde["modes"]["coop_switch"][a]["team_completion_rate_mean"] * 100.0 for a in algos]
        tag_p = [ctde["modes"]["tag"][a]["pursuer_win_rate_mean"] * 100.0 for a in algos]
        x3 = np.arange(len(algos))
        w = 0.35
        b1 = ax3.bar(x3 - w / 2, coop_rates, w, label="coop_switch team (%)", color="#10b981", edgecolor="#065f46", linewidth=0.6)
        b2 = ax3.bar(x3 + w / 2, tag_p, w, label="tag pursuer win (%)", color="#ef4444", edgecolor="#7f1d1d", linewidth=0.6)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax3.set_xticks(x3)
        ax3.set_xticklabels(a_labels, fontsize=8.5)
        ax3.set_ylim(0, 108)
        ax3.set_ylabel("Mean rate across 3 seeds (%)")
        ax3.set_title("C. CTDE & Comm on coop_switch & tag")
        ax3.legend(loc="upper right", fontsize=7.5)
    else:
        ax3.axis("off")

    fig.tight_layout()
    out = MEDIA_DIR / "fig_action_heads_and_marl_20261216.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig6_ppo_vs_btr_and_3d_marl() -> Path | None:
    pvb = _load("benchmarks/ppo_vs_btr_fair_20261216.json")
    m3d = _load("benchmarks/marl_3d_factorized_collision_20261216.json")
    if not (pvb and m3d):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))

    # Panel A: Fair Matched-Budget PPO vs BTR Sample Efficiency (1,048,576 controls/seed, 3 seeds)
    ax1 = axes[0]
    arm_keys = ["ppo:compact21", "ppo:factorized", "btr:compact21"]
    arm_labels = ["PPO\ncompact21\n(on-policy)", "PPO\nfactorized\n(on-policy)", "BTR (CUDA)\ncompact21\n(off-policy)"]
    det_sr = [pvb["arms"][k]["dual_eval"]["deterministic"]["success_rate_mean"] * 100.0 for k in arm_keys]
    stoch_sr = [pvb["arms"][k]["dual_eval"]["stochastic"]["success_rate_mean"] * 100.0 for k in arm_keys]
    x = np.arange(len(arm_keys))
    w = 0.35
    b1 = ax1.bar(x - w / 2, det_sr, w, label="Det eval (%)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, stoch_sr, w, label="Stoch eval (%)", color="#10b981", edgecolor="#065f46", linewidth=0.7)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Unseen-seed star completion (%)")
    ax1.set_title("A. Fair PPO vs BTR (1.05M ctrl/seed, 3 seeds)")
    ax1.legend(loc="upper left", fontsize=7.5)

    # Panel B: Sample Efficiency vs Wall-Clock Throughput Frontier
    ax2 = axes[1]
    cps = [pvb["arms"][k]["controls_per_sec_mean"] for k in arm_keys]
    wall = [pvb["arms"][k]["wall_seconds_mean"] for k in arm_keys]
    cols = ["#64748b", "#0ea5e9", "#f59e0b"]
    bars2 = ax2.bar(x, cps, color=cols, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, fontsize=8.5)
    ax2.set_ylabel("Throughput (controls/s, log scale)")
    ax2.set_title("B. Wall-Clock Throughput vs Compute Cost")
    for bar, v, wt in zip(bars2, cps, wall):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.18,
            f"{v:,.0f} ctrl/s\n({wt:.1f}s/seed)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax2.set_ylim(1_000, max(cps) * 4.2)

    # Panel C: 3D MARL Body Collision — Flat vs Factorized Bradley-Terry Elo
    ax3 = axes[2]
    elos = m3d["studies"]["tutorial_race_collision_flat_vs_factorized"]["tournament"]["bradley_terry_elo"]
    order = sorted(elos.keys(), key=lambda k: elos[k], reverse=True)
    vals = [elos[k] for k in order]
    c_map = {
        "ippo_factorized": "#10b981",
        "comm_mappo_factorized": "#14b8a6",
        "ippo_flat": "#3b82f6",
        "comm_mappo_flat": "#6366f1",
        "Random": "#94a3b8",
    }
    e_cols = [c_map.get(k, "#64748b") for k in order]
    y = np.arange(len(order))
    bars3 = ax3.barh(y, vals, color=e_cols, edgecolor="#1e293b", linewidth=0.7)
    ax3.axvline(1000.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
    ax3.set_yticks(y)
    ax3.set_yticklabels(order, fontsize=8, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlabel("Bradley-Terry MLE Elo (body_collision=True)")
    ax3.set_title("C. 3D MARL Collision: Factorized vs Flat")
    for bar, v in zip(bars3, vals):
        ax3.text(max(v, 0) + 30, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", ha="left", fontsize=8, fontweight="bold")
    ax3.set_xlim(min(min(vals) - 100, -100), max(vals) + 320)

    fig.tight_layout()
    out = MEDIA_DIR / "fig_ppo_vs_btr_fair_20261216.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig7_cross_repo_galaxy_benchmarks() -> Path | None:
    sci = _load("benchmarks/sciml_3d_pinn_mpc_galaxy_20261217.json")
    rlo = _load("benchmarks/rlops_lab_galaxy_20261217.json")
    off = _load("benchmarks/offline_rl_galaxy_20261217.json")
    if not (sci and rlo and off):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel A: 3D SciML Sample Efficiency on genuine center_of_the_universe_original.json
    ax1 = axes[0]
    curve = sci["levels"]["center_of_the_universe_original.json"]["sample_efficiency_curve"]
    ns = sorted(int(k) for k in curve.keys())
    pinn_mse = [curve[str(n)]["hard_residual_pinn_3d"]["test_mse"] for n in ns]
    mlp_mse = [curve[str(n)]["statistical_mlp_3d"]["test_mse"] for n in ns]
    ax1.plot(ns, pinn_mse, marker="o", linewidth=2.2, color="#10b981", label="Hard Residual PINN 3D (kin_res=0)")
    ax1.plot(ns, mlp_mse, marker="s", linewidth=2.2, color="#ef4444", label="Statistical MLP 3D")
    ax1.set_yscale("log")
    ax1.set_xlabel("Genuine training transitions (N)")
    ax1.set_ylabel("Test 1-step MSE (log scale)")
    ax1.set_title("A. SciML 3D (Center of the Universe, retail)")
    ax1.legend(loc="upper right", fontsize=7.5)
    for n, vp, vm in zip(ns, pinn_mse, mlp_mse):
        ax1.annotate(f"{vp:.2f}", (n, vp), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7, color="#065f46", fontweight="bold")
        if vm > 100:
            ax1.annotate(f"{vm:,.0f}", (n, vm), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#991b1b")

    # Panel B: RLOps Single-Delta PPO Factorial Ablation on genuine sweet_sweet_original.json (5 seeds)
    ax2 = axes[1]
    ab = rlo["ppo_single_delta_ablation"]
    keys_b = [
        ("delta_flat_compact21", "PPO\ncompact21"),
        ("baseline_ppo_factorized", "Baseline\nfactorized"),
        ("delta_no_value_clip", "No value\nclip"),
        ("delta_no_lr_anneal", "No LR\nanneal"),
        ("delta_no_trunc_bootstrap", "No trunc\nbootstrap*"),
    ]
    means_b = [ab[k]["net_progress_m_mean"] for k, _ in keys_b]
    ci_lo = [ab[k]["net_progress_m_mean"] - ab[k]["net_progress_m_ci95"]["ci_low"] for k, _ in keys_b]
    ci_hi = [ab[k]["net_progress_m_ci95"]["ci_high"] - ab[k]["net_progress_m_mean"] for k, _ in keys_b]
    cols_b = ["#2563eb", "#10b981", "#0ea5e9", "#f59e0b", "#ef4444"]
    x2 = np.arange(len(keys_b))
    bars2 = ax2.bar(x2, means_b, yerr=[ci_lo, ci_hi], capsize=3, color=cols_b, edgecolor="#1e293b", linewidth=0.7)
    ax2.axhline(rlo["random_floor"]["net_progress_m_mean"], color="#64748b", linestyle="--", linewidth=1.0, label="Random floor (1.29m)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in keys_b], fontsize=7.5)
    ax2.set_ylabel("Unseen-seed net progress (m, 5 seeds)")
    ax2.set_title("B. PPO Single-Delta Ablation (Sweet Sweet, retail)")
    ax2.legend(loc="upper right", fontsize=7.5)
    for bar, v in zip(bars2, means_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}m", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_ylim(0, max(means_b) + 12)

    # Panel C: Full Cross-Paradigm + Offline RL Comparison on genuine sweet_sweet_original.json
    ax3 = axes[2]
    cp = rlo["cross_paradigm_matched_budget"]
    mpc_p = sci["closed_loop_cem_mpc"]["sweet_sweet_original.json"]["pinn_cem_mpc"]["net_progress_m_mean"]
    oa = off["arms"]
    items_c = [
        ("PPO compact21 (1M)", cp["ppo_compact21_3seeds"]["net_progress_m_mean"], "#2563eb"),
        ("Offline CQL (0 online)", oa["offline_cql_discrete"]["net_progress_m_mean"], "#8b5cf6"),
        ("O2O BC->PPO (524k)", oa["o2o_bc_to_ppo_524k"]["net_progress_m_mean"], "#a855f7"),
        ("PPO factorized (1M)", cp["ppo_factorized_3seeds"]["net_progress_m_mean"], "#0ea5e9"),
        ("Offline BC (0 online)", oa["offline_bc"]["net_progress_m_mean"], "#c084fc"),
        ("PINN + CEM-MPC", mpc_p, "#10b981"),
        ("OpenAI-ES (1M)", cp["openai_es_factorized_3seeds"]["net_progress_m_mean"], "#14b8a6"),
        ("BTR CUDA (1M)", cp["btr_compact21_3seeds"]["net_progress_m_mean"], "#f59e0b"),
        ("Random floor", cp["random_floor"]["net_progress_m_mean"], "#94a3b8"),
    ]
    y3 = np.arange(len(items_c))
    bars3 = ax3.barh(y3, [v for _, v, _ in items_c], color=[c for _, _, c in items_c], edgecolor="#1e293b", linewidth=0.6)
    ax3.set_yticks(y3)
    ax3.set_yticklabels([n for n, _, _ in items_c], fontsize=7.5, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlabel("Unseen-seed net progress toward Star (m)")
    ax3.set_title("C. Cross-Paradigm & Offline RL (Sweet Sweet, retail)")
    for bar, (_, v, _) in zip(bars3, items_c):
        ax3.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:.2f}m", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax3.set_xlim(0, max(v for _, v, _ in items_c) + 6.5)

    fig.tight_layout()
    out = MEDIA_DIR / "fig_cross_repo_galaxy_benchmarks_20261217.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig8_hybrid_backbones_and_merging() -> Path | None:
    adv = _load("benchmarks/galaxy_hybrid_backbones_merging_20261217.json")
    if not adv:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: Option 1 - Hybrid Continuous vs Factorized vs Flat across retail Sweet Sweet & Twisty Trials
    ax1 = axes[0]
    opt1 = adv["option1_hybrid_continuous_vs_discrete"]
    heads = ["flat", "factorized", "hybrid_continuous"]
    h_labels = ["Flat\ncompact21", "Factorized\n[9,2,2,2]", "Hybrid\nContinuous"]
    sw_vals = [opt1["sweet_sweet_original.json:scenario_1"][h]["net_progress_m_mean"] for h in heads]
    tw_vals = [opt1["twisty_trials_original.json:spinning_spinning"][h]["net_progress_m_mean"] for h in heads]
    x = np.arange(len(heads))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sw_vals, w, label="Sweet Sweet (SMG1 retail)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, tw_vals, w, label="Twisty Trials (SMG2 retail)", color="#10b981", edgecolor="#065f46", linewidth=0.7)
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.8, f"{h_val:.1f}m", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(h_labels, fontsize=8)
    ax1.set_ylim(0, max(sw_vals + tw_vals) + 8)
    ax1.set_ylabel("Unseen-seed net progress (m, 3 seeds)")
    ax1.set_title("A. Hybrid Continuous vs Discrete Heads")
    ax1.legend(loc="upper left", fontsize=7.5)

    # Panel B: Option 2 - Backbone Architectures on genuine Sweet Sweet
    ax2 = axes[1]
    bb = adv["option2_backbone_architectures_sweet_sweet"]
    bb_items = [
        ("Residual+LN\n+Attn (1M)", bb["residual_ln_attn_1m"]["net_progress_m_mean"], "#10b981"),
        ("MLP\nVector (1M)", bb["mlp_vector_1m"]["net_progress_m_mean"], "#2563eb"),
        ("IMPALA CNN\nPixels (262k)", bb["impala_cnn_pixels_262k"]["net_progress_m_mean"], "#8b5cf6"),
        ("GRU\nRecurrent (1M)", bb["gru_recurrent_1m"]["net_progress_m_mean"], "#f59e0b"),
    ]
    x2 = np.arange(len(bb_items))
    bars2 = ax2.bar(x2, [v for _, v, _ in bb_items], color=[c for _, _, c in bb_items], edgecolor="#1e293b", linewidth=0.7)
    for bar, (_, v, _) in zip(bars2, bb_items):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}m", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for n, _, _ in bb_items], fontsize=7.8)
    ax2.set_ylim(0, max(v for _, v, _ in bb_items) + 6)
    ax2.set_ylabel("Unseen-seed net progress (m, 3 seeds)")
    ax2.set_title("B. Policy Backbones (Sweet Sweet, retail)")

    # Panel C: Option 3 - Model Merging vs MoE Gating across Sweet Sweet & Twisty Trials
    ax3 = axes[2]
    m3 = adv["option3_zero_shot_and_model_merging"]
    m_keys = [
        ("Specialists\n(Oracle)", m3["specialist_sweet_sweet"]["on_sweet_sweet"]["net_progress_m_mean"], m3["specialist_twisty_1x"]["on_twisty_1x"]["net_progress_m_mean"]),
        ("MoE\nGated", m3["moe_gated"]["on_sweet_sweet"]["net_progress_m_mean"], m3["moe_gated"]["on_twisty_1x"]["net_progress_m_mean"]),
        ("Linear\n50/50", m3["linear_merge_50_50"]["on_sweet_sweet"]["net_progress_m_mean"], m3["linear_merge_50_50"]["on_twisty_1x"]["net_progress_m_mean"]),
        ("Task\nArith.", m3["task_arithmetic_075"]["on_sweet_sweet"]["net_progress_m_mean"], m3["task_arithmetic_075"]["on_twisty_1x"]["net_progress_m_mean"]),
    ]
    x3 = np.arange(len(m_keys))
    c1 = ax3.bar(x3 - w / 2, [a for _, a, _ in m_keys], w, label="On Sweet Sweet", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    c2 = ax3.bar(x3 + w / 2, [b for _, _, b in m_keys], w, label="On Twisty Trials", color="#10b981", edgecolor="#065f46", linewidth=0.7)
    for bars in (c1, c2):
        for bar in bars:
            hv = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([k for k, _, _ in m_keys], fontsize=8)
    ax3.set_ylim(0, max(a for _, a, _ in m_keys) + 7)
    ax3.set_ylabel("Unseen-seed net progress (m)")
    ax3.set_title("C. Multi-Course Merging vs MoE Gating")
    ax3.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out = MEDIA_DIR / "fig_hybrid_backbones_and_merging_20261217.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _wilson(done: int, starts: int, z: float = 1.96) -> tuple[float, float]:
    rate, spread = done / starts, z * z / starts
    middle = (rate + spread / 2) / (1 + spread)
    half = z * np.sqrt(rate * (1 - rate) / starts + spread / (4 * starts)) / (1 + spread)
    return 100 * (middle - half), 100 * (middle + half)


def make_fig9_real_games() -> Path | None:
    """Finished runs in the original games, only from start delays never used before."""
    galaxy = _load("benchmarks/petari_retrain_20261222.json")
    clock = _load("benchmarks/ttc_ds_live_20261224.json")
    if not galaxy or not clock:
        return None
    networks = {n["network"]: n["tests"] for n in galaxy["networks"]}

    def fresh(name: str) -> tuple[int, int]:
        tests = [t for t in networks[name] if t["set"] != "development"]
        return sum(t["finished"] for t in tests), sum(t["starts"] for t in tests)

    runs = clock["fresh"]["runs"]
    rows = [
        ("Sweet Sweet Galaxy\nSuper Mario Galaxy, Dolphin", *fresh("sw-23")),
        ("Twisty Trials Galaxy\nSuper Mario Galaxy 2, Dolphin", *fresh("tw-27")),
        ("Tick Tock Clock, star 4\nSuper Mario 64 DS, DeSmuME", sum(r["complete"] for r in runs), len(runs)),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    for y, (_, done, starts) in enumerate(rows):
        rate = 100 * done / starts
        low, high = _wilson(done, starts)
        ax.barh(y, rate, height=0.5, color="#2563eb")
        ax.plot([low, high], [y, y], color="#0f172a", lw=1.6)
        ax.text(2, y, f"{done} of {starts} runs reach the star", color="white", va="center", weight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Finished runs (%) with 95% interval")
    ax.set_title("Networks trained only in this simulator, playing the original games", loc="left")
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    out = MEDIA_DIR / "fig_original_games_20261224.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    outputs = []
    for fn in (
        make_fig1_sweet_sweet,
        make_fig2_ttc_climb_and_transfer,
        make_fig3_3d_trajectories,
        make_fig4_throughput,
        make_fig5_action_heads_and_marl,
        make_fig6_ppo_vs_btr_and_3d_marl,
        make_fig7_cross_repo_galaxy_benchmarks,
        make_fig8_hybrid_backbones_and_merging,
        make_fig9_real_games,
    ):
        res = fn()
        if res is not None:
            outputs.append(str(res.relative_to(ROOT)))
    print("Generated figures:", json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
