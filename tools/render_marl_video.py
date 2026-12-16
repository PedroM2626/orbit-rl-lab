"""Render live-simulated Multi-Agent RL (MARL) episodes as animated GIFs and snapshots.

Runs `MarlBatchEnv` directly (CPU or GPU) with trained or policy-controlled agents and
renders an isometric 3D + top-down synchronized view of all `M` concurrent bodies, trails,
platforms, switches/coins, goal star, and live HUD scoreboard using Matplotlib + Pillow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.marl import MarlBatchEnv, MarlConfig
from train_marl import train_marl_run

AGENT_COLORS = ("#ef4444", "#3b82f6", "#10b981", "#f59e0b", "#a855f7", "#ec4899")


def _draw_frame(
    fig,
    ax,
    *,
    platforms: list[tuple[np.ndarray, np.ndarray]],
    goal_pos: np.ndarray,
    positions: np.ndarray,
    trails: list[list[np.ndarray]],
    alive: np.ndarray,
    scores: np.ndarray,
    mode: str,
    step_idx: int,
    max_steps: int,
    coins_pos: np.ndarray | None = None,
    coins_rem: np.ndarray | None = None,
    switches_pos: np.ndarray | None = None,
    switches_act: np.ndarray | None = None,
    unlocked: bool = True,
    winner_text: str = "",
) -> Image.Image:
    ax.cla()
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")

    # Draw platform outlines in X-Z plane with elevation shading
    for center, size in platforms:
        x0, z0 = center[0] - size[0] * 0.5, center[2] - size[2] * 0.5
        rect = plt.Rectangle(
            (x0, z0),
            size[0],
            size[2],
            facecolor="#1e293b",
            edgecolor="#475569",
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(rect)

    # Mode objects
    if mode == "coin_hoard" and coins_pos is not None and coins_rem is not None:
        rem = coins_pos[coins_rem]
        if len(rem):
            ax.scatter(rem[:, 0], rem[:, 2], s=42, c="#facc15", marker="o", edgecolors="#713f12", zorder=3, label="Coins")
    if mode == "coop_switch" and switches_pos is not None and switches_act is not None:
        for s_i, sp in enumerate(switches_pos):
            act = bool(switches_act[s_i])
            ax.scatter(
                [sp[0]], [sp[2]],
                s=130,
                c="#22c55e" if act else "#f97316",
                marker="s",
                edgecolors="white",
                linewidths=1.2,
                zorder=3,
            )

    # Goal star
    ax.scatter(
        [goal_pos[0]], [goal_pos[2]],
        s=220,
        c="#fde047" if unlocked else "#64748b",
        marker="*",
        edgecolors="#fef9c3",
        linewidths=0.9,
        zorder=4,
    )

    # Agent trails and positions
    m = len(positions)
    for i in range(m):
        col = AGENT_COLORS[i % len(AGENT_COLORS)]
        if len(trails[i]) >= 2:
            tr = np.asarray(trails[i][-25:])
            ax.plot(tr[:, 0], tr[:, 2], color=col, alpha=0.55, linewidth=1.6, zorder=4)
        lbl = f"Pursuer" if (mode == "tag" and i == 0) else f"A{i}"
        marker = "D" if (mode == "tag" and i == 0) else "o"
        alpha = 1.0 if alive[i] else 0.25
        ax.scatter(
            [positions[i, 0]], [positions[i, 2]],
            s=95 if alive[i] else 45,
            c=col,
            marker=marker,
            alpha=alpha,
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
            label=f"{lbl} (score={scores[i]:.0f})",
        )

    all_x = [p[0][0] for p in platforms] + [goal_pos[0]] + positions[:, 0].tolist()
    all_z = [p[0][2] for p in platforms] + [goal_pos[2]] + positions[:, 2].tolist()
    ax.set_xlim(min(all_x) - 5.0, max(all_x) + 5.0)
    ax.set_ylim(min(all_z) - 6.0, max(all_z) + 6.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("World X (m)", color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("World Z (m)", color="#cbd5e1", fontsize=8.5)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#334155")

    title = f"Orbit MARL [{mode}] | step {step_idx:03d}/{max_steps}"
    if mode == "coop_switch":
        title += f" | goal={'UNLOCKED' if unlocked else 'LOCKED'}"
    if winner_text:
        title += f" | {winner_text}"
    ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=8)
    ax.legend(
        loc="upper left",
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=7.5,
        ncol=2,
    )

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3].copy())


def render_marl_gif(
    level: Path,
    mode: str,
    algo: str,
    out_gif: Path,
    *,
    num_agents: int = 4,
    train_updates: int = 45,
    max_steps: int = 300,
    stride: int = 2,
    fps: int = 12,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> dict[str, object]:
    # 1. Train real policy on GPU/CPU
    train_cfg = MarlConfig(
        level=level,
        mode=mode,
        num_arenas=64,
        num_agents=num_agents,
        max_steps=max_steps,
        step_repeat=2,
        use_gpu=torch.cuda.is_available(),
        seed=seed,
    )
    train_out = train_marl_run(train_cfg, algo, steps=32, updates=train_updates, hidden=192)
    policies = train_out["policies"]

    # 2. Roll out one live arena on CPU and render frames
    import json
    level_data = json.loads(level.read_text(encoding="utf-8-sig"))
    platforms = [
        (np.asarray(p["position"], dtype=np.float32), np.asarray(p["size"], dtype=np.float32))
        for p in level_data.get("platforms", [])
        if p.get("shape", "box") == "box" and "position" in p and "size" in p
    ]

    eval_cfg = MarlConfig(
        level=level,
        mode=mode,
        num_arenas=1,
        num_agents=num_agents,
        max_steps=max_steps,
        step_repeat=2,
        use_gpu=False,
        seed=seed + 1000,
    )
    for pol in policies.values():
        pol.to("cpu").eval()

    frames: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=105)
    trails: list[list[np.ndarray]] = [[] for _ in range(num_agents)]
    winner_text = ""

    with MarlBatchEnv(eval_cfg) as env:
        obs, g_state = env.reset(seed + 1000)
        goal_np = env.goal_pos.cpu().numpy()
        coins_np = env.coin_positions.cpu().numpy()
        switches_np = env.switch_positions.cpu().numpy()

        for step_idx in range(1, max_steps + 1):
            with torch.no_grad():
                if mode == "tag":
                    ap, _, _ = policies["pursuer"].act(obs, g_state, deterministic=False)
                    ar, _, _ = policies["runner"].act(obs, g_state, deterministic=False)
                    acts = torch.cat((ap[:, :1], ar[:, 1:]), dim=1)
                else:
                    acts, _, _ = policies["shared"].act(obs, g_state, deterministic=False)

            out = env.step(acts)
            pre_pos = out["next_obs"][0, :, :3].cpu().numpy() * 50.0
            for i in range(num_agents):
                trails[i].append(pre_pos[i].copy())
            done = bool(out["done"][0].item())
            if done:
                w_idx = [i for i in range(num_agents) if bool(out["winners"][0, i].item())]
                if w_idx:
                    winner_text = f"WINNER: {','.join(f'A{i}' for i in w_idx)}"
                else:
                    winner_text = "TIMEOUT"

            if step_idx % stride == 0 or done or step_idx == 1:
                frame = _draw_frame(
                    fig,
                    ax,
                    platforms=platforms,
                    goal_pos=goal_np,
                    positions=pre_pos,
                    trails=trails,
                    alive=env.agent_alive[0].cpu().numpy(),
                    scores=env.agent_scores[0].cpu().numpy(),
                    mode=mode,
                    step_idx=step_idx,
                    max_steps=max_steps,
                    coins_pos=coins_np,
                    coins_rem=env.coins_remaining[0].cpu().numpy(),
                    switches_pos=switches_np,
                    switches_act=env.switches_active[0].cpu().numpy(),
                    unlocked=bool(env.goal_unlocked[0].item()),
                    winner_text=winner_text,
                )
                frames.append(frame)
            obs, g_state = out["obs"], out["global_state"]
            if done:
                # Hold final frame briefly
                frames.extend([frames[-1]] * 6)
                break

    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
            optimize=True,
        )
        if snapshot_path is not None:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            frames[-1].save(snapshot_path)

    return {
        "mode": mode,
        "algo": algo,
        "frames": len(frames),
        "winner_text": winner_text,
        "output": str(out_gif),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "tutorial.json")
    p.add_argument("--mode", choices=["race", "coin_hoard", "tag", "coop_switch"], default="race")
    p.add_argument("--algo", choices=["ippo", "mappo", "comm_mappo"], default="ippo")
    p.add_argument("--num-agents", type=int, default=4)
    p.add_argument("--train-updates", type=int, default=55)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args(argv)
    info = render_marl_gif(
        args.level,
        args.mode,
        args.algo,
        args.out,
        num_agents=args.num_agents,
        train_updates=args.train_updates,
        max_steps=args.max_steps,
        stride=args.stride,
        fps=args.fps,
        seed=args.seed,
        snapshot_path=args.snapshot,
    )
    print(info)


if __name__ == "__main__":
    main()
