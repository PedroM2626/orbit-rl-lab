"""3D SciML Dynamics & Model-Based CEM-MPC Benchmark (inspired by smw-sciml & nsmbds-rl).

Evaluates four neural dynamics families on genuine 30 Hz trajectories collected from Orbit's
Rust physics simulator on imported Super Mario Galaxy 1/2 courses:
  1. HardResidualPINN3D  -- enforces exact 3D semi-implicit Euler kinematics & local gravity
  2. SoftConstrainedPINN3D -- unconstrained output + soft kinematic consistency loss penalty
  3. StatisticalMLP3D    -- black-box residual-free MLP with matched parameter count
  4. StatisticalGRU3D    -- recurrent GRU over 8-step trajectory windows

Metrics:
  - Single-step test MSE (position + velocity)
  - 3D kinematic residual ||(p_{t+1} - p_t) - v_t * dt||^2
  - Multi-step autoregressive rollout RMSE at horizons 30, 60, and 120 controls
  - Sample-efficiency curve over N in {200, 500, 1000, 5000} genuine transitions
  - Closed-loop Model-Based CEM-MPC evaluation using the learned HardResidualPINN3D model
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]

from mario_rl.env import BatchEnv
from mario_rl.wrappers import action_table

DT = 1.0 / 30.0
GRAVITY_MAG = 25.0


def collect_genuine_trajectories(
    level: Path,
    variant: str,
    *,
    num_episodes: int = 48,
    ep_steps: int = 180,
    seed: int = 42,
) -> list[dict[str, np.ndarray]]:
    """Collect genuine 30 Hz trajectories from Orbit's Rust simulator (zero synthetic data)."""
    rng = np.random.default_rng(seed)
    table = action_table("compact21")[:, :5].astype(np.float32)
    episodes: list[dict[str, np.ndarray]] = []

    with BatchEnv(level, variant=variant, num_envs=num_episodes, seed=seed) as env:
        obs, _ = env.reset(seed)
        pos_list = [obs[:, :3].copy() * 50.0]
        vel_list = [obs[:, 3:6].copy() * 20.0]
        up_list = [obs[:, 6:9].copy()]
        grd_list = [(obs[:, 12:13] > 0.5).astype(np.float32)]
        act_list = []
        done_mask = np.zeros(num_episodes, dtype=bool)
        alive_steps = np.zeros(num_episodes, dtype=np.int32)

        # Piecewise-constant exploratory actions (hold 3..10 steps for rich jumps, spins, falls)
        cur_act_idx = rng.integers(0, len(table), size=num_episodes)
        hold_left = rng.integers(3, 11, size=num_episodes)

        for _ in range(ep_steps):
            reselect = hold_left <= 0
            if reselect.any():
                cur_act_idx[reselect] = rng.integers(0, len(table), size=int(reselect.sum()))
                hold_left[reselect] = rng.integers(3, 11, size=int(reselect.sum()))
            hold_left -= 1

            acts = table[cur_act_idx]
            nxt, _, term, trunc, _ = env.step(acts)
            act_list.append(acts.copy())
            pos_list.append(nxt[:, :3].copy() * 50.0)
            vel_list.append(nxt[:, 3:6].copy() * 20.0)
            up_list.append(nxt[:, 6:9].copy())
            grd_list.append((nxt[:, 12:13] > 0.5).astype(np.float32))

            newly_done = (~done_mask) & (term | trunc)
            alive_steps[~done_mask] += 1
            done_mask |= newly_done
            if done_mask.all():
                break

    pos_arr = np.stack(pos_list, axis=0)  # [T+1, E, 3]
    vel_arr = np.stack(vel_list, axis=0)
    up_arr = np.stack(up_list, axis=0)
    grd_arr = np.stack(grd_list, axis=0)
    act_arr = np.stack(act_list, axis=0)  # [T, E, 5]

    for e in range(num_episodes):
        t_len = int(alive_steps[e])
        if t_len >= 12:
            episodes.append(
                {
                    "pos": pos_arr[: t_len + 1, e],
                    "vel": vel_arr[: t_len + 1, e],
                    "up": up_arr[: t_len + 1, e],
                    "grd": grd_arr[: t_len + 1, e],
                    "act": act_arr[:t_len, e],
                }
            )
    return episodes


def build_transition_arrays(episodes: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    xs, ys, pos_t, vel_t, up_t, grd_t, act_t = [], [], [], [], [], [], []
    for ep in episodes:
        t = len(ep["act"])
        p0, p1 = ep["pos"][:t], ep["pos"][1 : t + 1]
        v0, v1 = ep["vel"][:t], ep["vel"][1 : t + 1]
        u0 = ep["up"][:t]
        g0 = ep["grd"][:t]
        a0 = ep["act"][:t]
        xs.append(np.concatenate([p0, v0, u0, g0, a0], axis=-1))  # 15 dims
        ys.append(np.concatenate([p1, v1], axis=-1))  # 6 dims
        pos_t.append(p0)
        vel_t.append(v0)
        up_t.append(u0)
        grd_t.append(g0)
        act_t.append(a0)
    return {
        "x": np.concatenate(xs, axis=0).astype(np.float32),
        "y": np.concatenate(ys, axis=0).astype(np.float32),
        "pos": np.concatenate(pos_t, axis=0).astype(np.float32),
        "vel": np.concatenate(vel_t, axis=0).astype(np.float32),
        "up": np.concatenate(up_t, axis=0).astype(np.float32),
        "grd": np.concatenate(grd_t, axis=0).astype(np.float32),
        "act": np.concatenate(act_t, axis=0).astype(np.float32),
    }


def build_sequence_arrays(episodes: list[dict[str, np.ndarray]], seq_len: int = 8) -> tuple[np.ndarray, np.ndarray]:
    seqs_x, seqs_y = [], []
    for ep in episodes:
        t = len(ep["act"])
        if t < seq_len:
            continue
        x = np.concatenate([ep["pos"][:t], ep["vel"][:t], ep["up"][:t], ep["grd"][:t], ep["act"][:t]], axis=-1)
        y = np.concatenate([ep["pos"][1 : t + 1], ep["vel"][1 : t + 1]], axis=-1)
        for start in range(0, t - seq_len + 1):
            seqs_x.append(x[start : start + seq_len])
            seqs_y.append(y[start + seq_len - 1])
    return np.asarray(seqs_x, dtype=np.float32), np.asarray(seqs_y, dtype=np.float32)


class HardResidualPINN3D(nn.Module):
    """Hard-constrained 3D physics residual model: exact semi-implicit Euler + local gravity prior."""

    def __init__(self, hidden: int = 160):
        super().__init__()
        # Input: vel(3) + up(3) + grounded(1) + action(5) = 12 (translation-invariant!)
        self.net = nn.Sequential(
            nn.Linear(12, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = x[..., 0:3]
        vel = x[..., 3:6]
        up = x[..., 6:9]
        grd = x[..., 9:10]
        act = x[..., 10:15]
        feats = torch.cat([vel / 20.0, up, grd, act], dim=-1)
        acc_res = self.net(feats) * 40.0
        # Local 3D gravity prior along -up when airborne
        acc_grav = -GRAVITY_MAG * up * (1.0 - grd)
        acc = acc_grav + acc_res
        next_vel = vel + acc * DT
        next_pos = pos + next_vel * DT
        return torch.cat([next_pos, next_vel], dim=-1)


class StatisticalMLP3D(nn.Module):
    """Black-box MLP predicting next (pos, vel) directly without kinematic constraints."""

    def __init__(self, hidden: int = 160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(15, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        self.register_buffer("x_mean", torch.zeros(15))
        self.register_buffer("x_std", torch.ones(15))
        self.register_buffer("y_mean", torch.zeros(6))
        self.register_buffer("y_std", torch.ones(6))

    def set_norm(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x_mean.copy_(x.mean(0))
        self.x_std.copy_(x.std(0).clamp(min=1e-3))
        self.y_mean.copy_(y.mean(0))
        self.y_std.copy_(y.std(0).clamp(min=1e-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.x_mean) / self.x_std
        return self.net(xn) * self.y_std + self.y_mean


class SoftConstrainedPINN3D(StatisticalMLP3D):
    """Unconstrained MLP trained with an additive soft 3D kinematic consistency penalty."""


class StatisticalGRU3D(nn.Module):
    """Recurrent GRU predicting next (pos, vel) from an 8-step window."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(15, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 6)
        self.register_buffer("x_mean", torch.zeros(15))
        self.register_buffer("x_std", torch.ones(15))
        self.register_buffer("y_mean", torch.zeros(6))
        self.register_buffer("y_std", torch.ones(6))

    def set_norm(self, x: torch.Tensor, y: torch.Tensor) -> None:
        flat = x.reshape(-1, 15)
        self.x_mean.copy_(flat.mean(0))
        self.x_std.copy_(flat.std(0).clamp(min=1e-3))
        self.y_mean.copy_(y.mean(0))
        self.y_std.copy_(y.std(0).clamp(min=1e-3))

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        xn = (seq_x - self.x_mean) / self.x_std
        out, _ = self.gru(xn)
        return self.head(out[:, -1]) * self.y_std + self.y_mean


def train_step_model(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    *,
    soft_kin_weight: float = 0.0,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> float:
    torch.manual_seed(seed)
    if hasattr(model, "set_norm"):
        model.set_norm(x_tr, y_tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(x_tr)
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=x_tr.device)
        for idx in perm.split(min(batch_size, n)):
            xb, yb = x_tr[idx], y_tr[idx]
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if soft_kin_weight > 0.0:
                pos0 = xb[:, 0:3]
                pred_pos = pred[:, 0:3]
                pred_vel = pred[:, 3:6]
                kin_res = F.mse_loss(pred_pos - pos0, pred_vel * DT)
                loss = loss + soft_kin_weight * kin_res
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    if x_tr.is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - t0


@torch.no_grad()
def evaluate_step_model(
    model: nn.Module,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    test_episodes: list[dict[str, np.ndarray]],
    *,
    is_gru: bool = False,
    seq_len: int = 8,
) -> dict[str, object]:
    model.eval()
    device = x_te.device
    pred = model(x_te)
    mse_total = float(F.mse_loss(pred, y_te).item())
    mse_pos = float(F.mse_loss(pred[:, 0:3], y_te[:, 0:3]).item())
    mse_vel = float(F.mse_loss(pred[:, 3:6], y_te[:, 3:6]).item())

    pos0 = x_te[:, -1, 0:3] if is_gru else x_te[:, 0:3]
    kin_res = float(F.mse_loss(pred[:, 0:3] - pos0, pred[:, 3:6] * DT).item())

    # Autoregressive rollout drift at horizons 30, 60, 120
    rollout_errs: dict[int, list[float]] = {30: [], 60: [], 120: []}
    for ep in test_episodes:
        t_len = len(ep["act"])
        if t_len < 32:
            continue
        max_h = min(120, t_len)
        cur_pos = torch.tensor(ep["pos"][0], dtype=torch.float32, device=device)
        cur_vel = torch.tensor(ep["vel"][0], dtype=torch.float32, device=device)
        history = []
        if is_gru:
            for k in range(seq_len):
                idx = min(k, t_len - 1)
                row = np.concatenate([ep["pos"][idx], ep["vel"][idx], ep["up"][idx], ep["grd"][idx], ep["act"][idx]])
                history.append(torch.tensor(row, dtype=torch.float32, device=device))
            start_h = seq_len
            cur_pos = torch.tensor(ep["pos"][seq_len], dtype=torch.float32, device=device)
            cur_vel = torch.tensor(ep["vel"][seq_len], dtype=torch.float32, device=device)
        else:
            start_h = 0

        for step in range(start_h, max_h):
            up_t = torch.tensor(ep["up"][step], dtype=torch.float32, device=device)
            grd_t = torch.tensor(ep["grd"][step], dtype=torch.float32, device=device)
            act_t = torch.tensor(ep["act"][step], dtype=torch.float32, device=device)
            x_step = torch.cat([cur_pos, cur_vel, up_t, grd_t, act_t], dim=-1)
            if is_gru:
                history = history[1:] + [x_step]
                out = model(torch.stack(history, dim=0).unsqueeze(0)).squeeze(0)
            else:
                out = model(x_step.unsqueeze(0)).squeeze(0)
            cur_pos = out[0:3].clamp(-500.0, 500.0)
            cur_vel = out[3:6].clamp(-80.0, 80.0)
            h_done = step - start_h + 1
            if h_done in rollout_errs:
                gt_pos = torch.tensor(ep["pos"][step + 1], dtype=torch.float32, device=device)
                rollout_errs[h_done].append(float(torch.linalg.vector_norm(cur_pos - gt_pos).item()))

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "test_mse": round(mse_total, 6),
        "test_mse_pos": round(mse_pos, 6),
        "test_mse_vel": round(mse_vel, 6),
        "kinematic_residual": round(kin_res, 8),
        "rollout_pos_err_m": {
            f"h{h}": (round(float(np.mean(v)), 3) if v else None)
            for h, v in rollout_errs.items()
        },
    }


@torch.no_grad()
def evaluate_pinn_cem_mpc(
    pinn: HardResidualPINN3D,
    level: Path,
    variant: str,
    *,
    episodes: int = 12,
    max_decisions: int = 180,
    horizon: int = 12,
    population: int = 128,
    elites: int = 16,
    iters: int = 3,
    seed: int = 1042,
) -> dict[str, object]:
    """Closed-loop CEM-MPC planner over the learned HardResidualPINN3D dynamics model."""
    device = next(pinn.parameters()).device
    pinn.eval()
    data = json.loads(level.read_text(encoding="utf-8-sig"))
    chosen = variant or data.get("default_variant", "")
    sel = next(v for v in data["variants"] if v["id"] == chosen)
    goal = next(c for c in data["collectibles"] if c["id"] == sel["goal_star"])
    goal_t = torch.tensor(goal["position"], dtype=torch.float32, device=device)

    table = action_table("compact21")[:, :5].astype(np.float32)
    table_t = torch.tensor(table, dtype=torch.float32, device=device)
    n_acts = len(table)

    def run_policy(use_mpc: bool) -> dict[str, object]:
        rng = np.random.default_rng(seed)
        best_dists = []
        returns = []
        wins = 0
        t0 = time.perf_counter()
        total_ctrl = 0
        with BatchEnv(level, variant=chosen, num_envs=1, seed=seed) as env:
            for ep in range(episodes):
                obs, _ = env.reset(seed + ep)
                pos0 = obs[0, :3] * 50.0
                start_d = float(np.linalg.norm(pos0 - goal["position"]))
                best_d = start_d
                ep_ret = 0.0
                won = False
                for _ in range(max_decisions):
                    if not use_mpc:
                        act_idx = int(rng.integers(0, n_acts))
                    else:
                        p0 = torch.tensor(obs[0, :3] * 50.0, dtype=torch.float32, device=device)
                        v0 = torch.tensor(obs[0, 3:6] * 20.0, dtype=torch.float32, device=device)
                        u0 = torch.tensor(obs[0, 6:9], dtype=torch.float32, device=device)
                        g0 = torch.tensor([1.0 if obs[0, 12] > 0.5 else 0.0], dtype=torch.float32, device=device)
                        probs = torch.full((horizon, n_acts), 1.0 / n_acts, device=device)
                        best_seq0 = 0
                        for _it in range(iters):
                            seq = torch.multinomial(probs, population, replacement=True).T  # [P, H]
                            pos = p0.unsqueeze(0).expand(population, 3).clone()
                            vel = v0.unsqueeze(0).expand(population, 3).clone()
                            up = u0.unsqueeze(0).expand(population, 3)
                            grd = g0.unsqueeze(0).expand(population, 1)
                            cost = torch.zeros(population, device=device)
                            for h_i in range(horizon):
                                a_vec = table_t[seq[:, h_i]]
                                x_in = torch.cat([pos, vel, up, grd, a_vec], dim=-1)
                                nxt = pinn(x_in)
                                pos, vel = nxt[:, 0:3], nxt[:, 3:6]
                                # Penalize falling below starting altitude and reward moving toward goal
                                dist = torch.linalg.vector_norm(pos - goal_t, dim=-1)
                                fall_pen = F.relu(p0[1] - 3.0 - pos[:, 1]) * 15.0
                                cost = cost + dist + fall_pen
                                grd = torch.zeros_like(grd)
                            elite_idx = torch.topk(cost, elites, largest=False).indices
                            best_seq0 = int(seq[elite_idx[0], 0].item())
                            elite_seq = seq[elite_idx]  # [E, H]
                            one_hot = F.one_hot(elite_seq, n_acts).float().mean(dim=0)  # [H, A]
                            probs = (0.7 * one_hot + 0.3 / n_acts).clamp(min=1e-4)
                            probs = probs / probs.sum(dim=-1, keepdim=True)
                        act_idx = best_seq0

                    first = table[act_idx : act_idx + 1]
                    held = first.copy()
                    held[:, [2, 4]] = 0.0
                    obs, rew, term, trunc, _ = env.step_repeat(first, held, 2)
                    total_ctrl += 2
                    ep_ret += float(rew[0])
                    cur_d = float(np.linalg.norm(obs[0, :3] * 50.0 - goal["position"]))
                    best_d = min(best_d, cur_d)
                    if term[0] or trunc[0]:
                        won = bool(term[0] and not trunc[0] and env.state(0).get("success", False))
                        break
                best_dists.append(best_d)
                returns.append(ep_ret)
                wins += int(won)
        elapsed = time.perf_counter() - t0
        return {
            "episodes": episodes,
            "wins": wins,
            "start_goal_dist_m": round(start_d, 3),
            "closest_goal_dist_m_mean": round(float(np.mean(best_dists)), 3),
            "closest_goal_dist_m_best": round(float(np.min(best_dists)), 3),
            "net_progress_m_mean": round(start_d - float(np.mean(best_dists)), 3),
            "mean_return": round(float(np.mean(returns)), 3),
            "controls_per_sec": round(total_ctrl / max(elapsed, 1e-6), 1),
        }

    return {
        "random_floor": run_policy(use_mpc=False),
        "pinn_cem_mpc": run_policy(use_mpc=True),
    }


def benchmark_level(level: Path, variant: str, device: torch.device) -> dict[str, object]:
    episodes = collect_genuine_trajectories(level, variant, num_episodes=48, ep_steps=180, seed=42)
    n_ep = len(episodes)
    n_tr = max(1, int(0.7 * n_ep))
    tr_eps, te_eps = episodes[:n_tr], episodes[n_tr:]
    tr_arr = build_transition_arrays(tr_eps)
    te_arr = build_transition_arrays(te_eps)
    tr_seq_x, tr_seq_y = build_sequence_arrays(tr_eps, seq_len=8)
    te_seq_x, te_seq_y = build_sequence_arrays(te_eps, seq_len=8)

    x_tr_all = torch.tensor(tr_arr["x"], device=device)
    y_tr_all = torch.tensor(tr_arr["y"], device=device)
    x_te = torch.tensor(te_arr["x"], device=device)
    y_te = torch.tensor(te_arr["y"], device=device)

    models_out = {}
    trained_hard_pinn = None
    for name, cls, soft_w in (
        ("hard_residual_pinn_3d", HardResidualPINN3D, 0.0),
        ("soft_constrained_pinn_3d", SoftConstrainedPINN3D, 10.0),
        ("statistical_mlp_3d", StatisticalMLP3D, 0.0),
    ):
        m = cls(hidden=160).to(device)
        train_s = train_step_model(m, x_tr_all, y_tr_all, soft_kin_weight=soft_w, epochs=120, seed=42)
        res = evaluate_step_model(m, x_te, y_te, te_eps, is_gru=False)
        res["train_seconds"] = round(train_s, 2)
        models_out[name] = res
        if name == "hard_residual_pinn_3d":
            trained_hard_pinn = m
        print(
            f"  [{level.name}] {name:24s} -> MSE={res['test_mse']:.5f} | kin_res={res['kinematic_residual']:.2e} | "
            f"h30={res['rollout_pos_err_m']['h30']}m | h120={res['rollout_pos_err_m']['h120']}m",
            flush=True,
        )

    gru = StatisticalGRU3D(hidden=128).to(device)
    gx_tr = torch.tensor(tr_seq_x, device=device)
    gy_tr = torch.tensor(tr_seq_y, device=device)
    gx_te = torch.tensor(te_seq_x, device=device)
    gy_te = torch.tensor(te_seq_y, device=device)
    train_s = train_step_model(gru, gx_tr, gy_tr, epochs=80, seed=42)
    gru_res = evaluate_step_model(gru, gx_te, gy_te, te_eps, is_gru=True, seq_len=8)
    gru_res["train_seconds"] = round(train_s, 2)
    models_out["statistical_gru_3d"] = gru_res
    print(
        f"  [{level.name}] {'statistical_gru_3d':24s} -> MSE={gru_res['test_mse']:.5f} | kin_res={gru_res['kinematic_residual']:.2e} | "
        f"h30={gru_res['rollout_pos_err_m']['h30']}m | h120={gru_res['rollout_pos_err_m']['h120']}m",
        flush=True,
    )

    # Sample-efficiency curve N in {200, 500, 1000, 5000}
    sample_curve = {}
    for n_sub in (200, 500, 1000, 5000):
        k = min(n_sub, len(x_tr_all))
        row = {}
        for name, cls, soft_w in (
            ("hard_residual_pinn_3d", HardResidualPINN3D, 0.0),
            ("statistical_mlp_3d", StatisticalMLP3D, 0.0),
        ):
            m = cls(hidden=160).to(device)
            train_step_model(m, x_tr_all[:k], y_tr_all[:k], soft_kin_weight=soft_w, epochs=120, seed=42)
            ev = evaluate_step_model(m, x_te, y_te, te_eps, is_gru=False)
            row[name] = {"test_mse": ev["test_mse"], "kinematic_residual": ev["kinematic_residual"]}
        sample_curve[str(k)] = row
        print(
            f"  [{level.name}] N={k:4d} -> HardPINN MSE={row['hard_residual_pinn_3d']['test_mse']:.5f} vs "
            f"MLP MSE={row['statistical_mlp_3d']['test_mse']:.5f}",
            flush=True,
        )

    return {
        "level": level.name,
        "variant": variant,
        "retail_local_only": level.name.endswith("_original.json"),
        "train_transitions": int(len(x_tr_all)),
        "test_transitions": int(len(x_te)),
        "models": models_out,
        "sample_efficiency_curve": sample_curve,
        "trained_hard_pinn": trained_hard_pinn,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "sciml_3d_pinn_mpc_galaxy_20261217.json")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dt": DT,
        "levels": {},
        "closed_loop_cem_mpc": {},
    }

    targets = [
        (ROOT / "levels" / "center_of_the_universe_original.json", "course_before_bowser"),
        (ROOT / "levels" / "sweet_sweet_original.json", "scenario_1"),
    ]
    for lvl, var in targets:
        if not lvl.is_file():
            raise FileNotFoundError(f"Genuine retail level missing: {lvl}")
        print(f"=== SciML 3D Benchmark on genuine {lvl.name} ({var}) ===", flush=True)
        res = benchmark_level(lvl, var, device)
        hard_pinn = res.pop("trained_hard_pinn")
        report["levels"][lvl.name] = res
        if lvl.name == "sweet_sweet_original.json":
            print(f"=== Closed-loop CEM-MPC on genuine {lvl.name} ===", flush=True)
            mpc_res = evaluate_pinn_cem_mpc(hard_pinn, lvl, var, episodes=12, max_decisions=180)
            report["closed_loop_cem_mpc"][lvl.name] = mpc_res
            print("  CEM-MPC vs Random:", mpc_res, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved SciML 3D + CEM-MPC report to {args.out}")


if __name__ == "__main__":
    main()
