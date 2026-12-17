"""Direct 4-Family World Model Comparison on Genuine SMG1/SMG2 Retail Courses.

Compares four distinct World Model paradigms under an identical real-transition budget
(32,768 genuine 30 Hz transitions per seed across 3 seeds, identical `compact21` action
space, identical unseen-seed full-start evaluation):
  1. `mlp_cem_mpc`  -- Unconstrained black-box MLP 3D dynamics + learned reward + batched CEM-MPC
  2. `pinn_cem_mpc` -- HardResidualPINN3D (exact semi-implicit Euler kinematics) + reward + CEM-MPC
  3. `rssm_dreamer` -- CompactRSSM (Gaussian stochastic/deterministic latent) + imagined actor-critic
  4. `tdmpc2_lite`  -- Implicit latent dynamics (EMA temporal consistency, zero obs reconstruction)
                       + twin latent Q + policy prior + latent MPPI/CEM planner

All trajectories come directly from Orbit's Rust physics simulator on genuine imported
Super Mario Galaxy 1/2 courses (`sweet_sweet_original.json` and `twisty_trials_original.json`).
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
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.env import BatchEnv
from mario_rl.learners import SequenceReplay, WorldModelAgent
from mario_rl.wrappers import action_table

DT = 1.0 / 30.0
GRAVITY_MAG = 25.0


def _obs_to_kin(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos = obs[:, :3].astype(np.float32) * 50.0
    vel = obs[:, 3:6].astype(np.float32) * 20.0
    up = obs[:, 6:9].astype(np.float32)
    grd = (obs[:, 12:13] > 0.5).astype(np.float32)
    return pos, vel, up, grd


class StateDynamicsModel(nn.Module):
    """Explicit 3D state dynamics + reward predictor (Unconstrained MLP or HardResidualPINN3D)."""

    def __init__(self, obs_dim: int, mode: str = "pinn", hidden: int = 192):
        super().__init__()
        self.mode = mode
        in_dim = 15  # pos(3) + vel(3) + up(3) + grd(1) + act(5)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.dyn_head = nn.Linear(hidden, 3 if mode == "pinn" else 6)
        self.rew_head = nn.Sequential(
            nn.Linear(obs_dim + 5, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def step_kin(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        up: torch.Tensor,
        grd: torch.Tensor,
        act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([pos / 50.0, vel / 20.0, up, grd, act], dim=-1)
        h = self.trunk(x)
        out = self.dyn_head(h)
        if self.mode == "pinn":
            g_vec = -GRAVITY_MAG * up * (1.0 - grd)
            accel = out + g_vec
            v_next = vel + accel * DT
            p_next = pos + vel * DT
        else:
            p_next = pos + out[:, :3]
            v_next = vel + out[:, 3:6]
        return p_next, v_next

    def predict_reward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.rew_head(torch.cat([obs.clamp(-20.0, 20.0), act], dim=-1)).squeeze(-1)


class TDMPC2Lite(nn.Module):
    """Implicit latent-space world model (TD-MPC2 style): zero observation reconstruction."""

    def __init__(self, obs_dim: int, num_actions: int = 21, latent_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.latent_dim = latent_dim

        def _mlp(in_d: int, out_d: int, h: int = hidden) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Linear(h, out_d),
            )

        self.encoder = nn.Sequential(_mlp(obs_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.target_encoder = nn.Sequential(_mlp(obs_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.dynamics = nn.Sequential(_mlp(latent_dim + 5, latent_dim), nn.LayerNorm(latent_dim))
        self.reward_head = _mlp(latent_dim + 5, 1, hidden // 2)
        self.q1 = _mlp(latent_dim + 5, 1, hidden // 2)
        self.q2 = _mlp(latent_dim + 5, 1, hidden // 2)
        self.target_q1 = _mlp(latent_dim + 5, 1, hidden // 2)
        self.target_q2 = _mlp(latent_dim + 5, 1, hidden // 2)
        self.target_q1.load_state_dict(self.q1.state_dict())
        self.target_q2.load_state_dict(self.q2.state_dict())
        for p in list(self.target_q1.parameters()) + list(self.target_q2.parameters()):
            p.requires_grad_(False)

        self.policy_prior = _mlp(latent_dim, num_actions, hidden // 2)

    @torch.no_grad()
    def ema_update(self, tau: float = 0.01) -> None:
        for p, tp in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            tp.data.lerp_(p.data, tau)
        for p, tp in zip(self.q1.parameters(), self.target_q1.parameters()):
            tp.data.lerp_(p.data, tau)
        for p, tp in zip(self.q2.parameters(), self.target_q2.parameters()):
            tp.data.lerp_(p.data, tau)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs.clamp(-20.0, 20.0))

    @torch.no_grad()
    def encode_target(self, obs: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(obs.clamp(-20.0, 20.0))

    def next_latent(self, z: torch.Tensor, act_vec: torch.Tensor) -> torch.Tensor:
        return self.dynamics(torch.cat([z, act_vec], dim=-1))

    def predict_reward(self, z: torch.Tensor, act_vec: torch.Tensor) -> torch.Tensor:
        return self.reward_head(torch.cat([z, act_vec], dim=-1)).squeeze(-1)

    def q_values(self, z: torch.Tensor, act_vec: torch.Tensor, target: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, act_vec], dim=-1)
        if target:
            return self.target_q1(za).squeeze(-1), self.target_q2(za).squeeze(-1)
        return self.q1(za).squeeze(-1), self.q2(za).squeeze(-1)


class TransitionBuffer:
    """Flat transition ring buffer for explicit dynamics & TD-MPC2-lite."""

    def __init__(self, obs_dim: int, capacity: int = 40_000):
        self.cap = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act_idx = np.zeros(capacity, dtype=np.int64)
        self.act_vec = np.zeros((capacity, 5), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add_batch(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        act_idx: np.ndarray,
        act_vec: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
    ) -> None:
        n = len(obs)
        idx = (np.arange(n) + self.pos) % self.cap
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.act_idx[idx] = act_idx
        self.act_vec[idx] = act_vec
        self.rew[idx] = rew
        self.done[idx] = done.astype(np.float32)
        self.pos = (self.pos + n) % self.cap
        self.size = min(self.cap, self.size + n)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "next_obs": self.next_obs[idx],
            "act_idx": self.act_idx[idx],
            "act_vec": self.act_vec[idx],
            "rew": self.rew[idx],
            "done": self.done[idx],
        }


@torch.no_grad()
def plan_explicit_cem_mpc(
    model: StateDynamicsModel,
    obs_np: np.ndarray,
    table_t: torch.Tensor,
    *,
    horizon: int = 12,
    pop: int = 48,
    elites: int = 8,
    iters: int = 2,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    """Batched GPU CEM-MPC over discrete `compact21` action sequences for E environments."""
    E = len(obs_np)
    A = table_t.shape[0]
    pos0, vel0, up0, grd0 = _obs_to_kin(obs_np)
    pos_t = torch.as_tensor(pos0, device=device)  # [E, 3]
    vel_t = torch.as_tensor(vel0, device=device)
    up_t = torch.as_tensor(up0, device=device)
    grd_t = torch.as_tensor(grd0, device=device)
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)

    # Goal direction from obs (normalized vector to star is stored in obs[:, 9:12] in Orbit's lidar/compact obs)
    goal_dir = obs_t[:, 9:12]
    goal_norm = goal_dir.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    goal_unit = goal_dir / goal_norm

    probs = torch.full((E, horizon, A), 1.0 / A, device=device)
    best_first = torch.zeros(E, dtype=torch.long, device=device)

    for _ in range(iters):
        # Sample [E, P, H] action indices
        flat_probs = probs.unsqueeze(1).expand(E, pop, horizon, A).reshape(-1, A)
        seq_idx = torch.multinomial(flat_probs, 1).view(E, pop, horizon)

        p = pos_t.unsqueeze(1).expand(E, pop, 3).reshape(E * pop, 3).clone()
        v = vel_t.unsqueeze(1).expand(E, pop, 3).reshape(E * pop, 3).clone()
        u = up_t.unsqueeze(1).expand(E, pop, 3).reshape(E * pop, 3)
        g = grd_t.unsqueeze(1).expand(E, pop, 1).reshape(E * pop, 1)
        g_dir = goal_unit.unsqueeze(1).expand(E, pop, 3).reshape(E * pop, 3)
        p_init = p.clone()

        # First-step learned reward + multi-step kinematic progress & fall safety
        a0 = table_t[seq_idx[:, :, 0].reshape(-1)]
        o0 = obs_t.unsqueeze(1).expand(E, pop, -1).reshape(E * pop, -1)
        score = model.predict_reward(o0, a0)

        for t in range(horizon):
            at = table_t[seq_idx[:, :, t].reshape(-1)]
            p_next, v_next = model.step_kin(p, v, u, g, at)
            # Progress along goal direction + penalize steep downward falls
            dp = p_next - p
            prog = (dp * g_dir).sum(dim=-1)
            height_drop = ((p_next - p_init) * u).sum(dim=-1).clamp_max(0.0)
            score = score + (0.97**t) * (1.2 * prog + 0.15 * height_drop)
            p, v = p_next, v_next

        score = score.view(E, pop)
        top_idx = score.topk(elites, dim=1).indices  # [E, elites]
        best_first = seq_idx.gather(1, top_idx[:, :1].unsqueeze(-1).expand(E, 1, horizon))[:, 0, 0]

        elite_seqs = seq_idx.gather(1, top_idx.unsqueeze(-1).expand(E, elites, horizon))  # [E, elites, H]
        one_hot = F.one_hot(elite_seqs, num_classes=A).float().mean(dim=1)  # [E, H, A]
        probs = (0.75 * one_hot + 0.25 / A).clamp_min(1e-4)
        probs = probs / probs.sum(dim=-1, keepdim=True)

    return best_first.cpu().numpy(), int(E * pop * horizon * iters)


@torch.no_grad()
def plan_tdmpc2_mppi(
    model: TDMPC2Lite,
    obs_np: np.ndarray,
    table_t: torch.Tensor,
    *,
    horizon: int = 8,
    pop: int = 48,
    elites: int = 8,
    iters: int = 2,
    gamma: float = 0.99,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    """Batched GPU latent-space MPPI/CEM planner for TD-MPC2-lite."""
    E = len(obs_np)
    A = table_t.shape[0]
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    z0 = model.encode(obs_t)  # [E, D]
    D = z0.shape[-1]

    # Seed probabilities from learned policy prior at z0
    prior_p = F.softmax(model.policy_prior(z0), dim=-1)  # [E, A]
    probs = (0.6 * prior_p.unsqueeze(1).expand(E, horizon, A) + 0.4 / A).clone()
    best_first = torch.zeros(E, dtype=torch.long, device=device)

    for _ in range(iters):
        flat_probs = probs.unsqueeze(1).expand(E, pop, horizon, A).reshape(-1, A)
        seq_idx = torch.multinomial(flat_probs, 1).view(E, pop, horizon)
        z = z0.unsqueeze(1).expand(E, pop, D).reshape(E * pop, D)
        ret = torch.zeros(E * pop, device=device)
        disc = 1.0
        for t in range(horizon):
            at = table_t[seq_idx[:, :, t].reshape(-1)]
            ret = ret + disc * model.predict_reward(z, at)
            z = model.next_latent(z, at)
            disc *= gamma
        # Terminal value via twin Q under policy prior
        term_a_idx = model.policy_prior(z).argmax(dim=-1)
        term_a = table_t[term_a_idx]
        q1, q2 = model.q_values(z, term_a, target=False)
        ret = ret + disc * torch.minimum(q1, q2)

        ret = ret.view(E, pop)
        top_vals, top_idx = ret.topk(elites, dim=1)
        best_first = seq_idx.gather(1, top_idx[:, :1].unsqueeze(-1).expand(E, 1, horizon))[:, 0, 0]

        # MPPI temperature-weighted elite update
        w = F.softmax((top_vals - top_vals.max(dim=1, keepdim=True).values) * 2.0, dim=1)  # [E, elites]
        elite_seqs = seq_idx.gather(1, top_idx.unsqueeze(-1).expand(E, elites, horizon))
        one_hot = F.one_hot(elite_seqs, num_classes=A).float()  # [E, elites, H, A]
        weighted = (one_hot * w.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [E, H, A]
        probs = (0.8 * weighted + 0.2 / A).clamp_min(1e-4)
        probs = probs / probs.sum(dim=-1, keepdim=True)

    return best_first.cpu().numpy(), int(E * pop * horizon * iters)


def collect_warmup(
    level: Path,
    variant: str,
    n_transitions: int,
    seed: int,
    table_np: np.ndarray,
    num_envs: int = 32,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    steps = n_transitions // num_envs
    obs_l, nxt_l, aidx_l, avec_l, rew_l, done_l, first_l = [], [], [], [], [], [], []
    with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed) as env:
        obs, _ = env.reset(seed)
        is_first = np.ones(num_envs, dtype=bool)
        cur_a = rng.integers(0, len(table_np), size=num_envs)
        hold = rng.integers(2, 9, size=num_envs)
        for _ in range(steps):
            sel = hold <= 0
            if sel.any():
                cur_a[sel] = rng.integers(0, len(table_np), size=int(sel.sum()))
                hold[sel] = rng.integers(2, 9, size=int(sel.sum()))
            hold -= 1
            avec = table_np[cur_a]
            nxt, rew, term, trunc, _ = env.step(avec)
            done = term | trunc
            obs_l.append(obs.copy())
            nxt_l.append(nxt.copy())
            aidx_l.append(cur_a.copy())
            avec_l.append(avec.copy())
            rew_l.append(rew.astype(np.float32).copy())
            done_l.append(done.copy())
            first_l.append(is_first.copy())
            obs = nxt
            is_first = done.copy()
    return {
        "obs": np.stack(obs_l, axis=0),
        "next_obs": np.stack(nxt_l, axis=0),
        "act_idx": np.stack(aidx_l, axis=0),
        "act_vec": np.stack(avec_l, axis=0),
        "rew": np.stack(rew_l, axis=0),
        "done": np.stack(done_l, axis=0),
        "is_first": np.stack(first_l, axis=0),
    }


def eval_policy_full_start(
    level: Path,
    variant: str,
    act_fn,
    table_np: np.ndarray,
    *,
    seed: int,
    num_envs: int = 16,
    max_steps: int = 400,
    reset_hook=None,
) -> dict[str, float]:
    plan_times = []
    planned_total = 0
    with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed) as env:
        obs, _ = env.reset(seed)
        if reset_hook is not None:
            reset_hook(np.ones(num_envs, dtype=bool))
        start_pos = obs[:, :3].copy() * 50.0
        best_dist = np.zeros(num_envs, dtype=np.float32)
        alive = np.ones(num_envs, dtype=bool)
        wins = 0
        for _ in range(max_steps):
            t0 = time.perf_counter()
            a_idx, n_plan = act_fn(obs)
            plan_times.append((time.perf_counter() - t0) * 1000.0)
            planned_total += n_plan
            obs, _, term, trunc, info = env.step(table_np[a_idx])
            pos = obs[:, :3] * 50.0
            d = np.linalg.norm(pos - start_pos, axis=-1)
            best_dist = np.where(alive, np.maximum(best_dist, d), best_dist)
            if isinstance(info, dict) and "stars" in info:
                wins += int(((info["stars"] > 0) & alive).sum())
            done = term | trunc
            if reset_hook is not None and done.any():
                reset_hook(done)
            alive &= ~done
            if not alive.any():
                break
    return {
        "mean_progress_m": float(best_dist.mean()),
        "std_progress_m": float(best_dist.std()),
        "max_progress_m": float(best_dist.max()),
        "star_wins": int(wins),
        "mean_plan_ms_per_batch": float(np.mean(plan_times)),
        "mean_plan_ms_per_env": float(np.mean(plan_times) / num_envs),
        "eval_planned_steps": int(planned_total),
    }


def train_and_eval_explicit_wm(
    mode: str,
    level: Path,
    variant: str,
    warmup: dict[str, np.ndarray],
    table_np: np.ndarray,
    table_t: torch.Tensor,
    *,
    seed: int,
    rounds: int,
    round_transitions: int,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 101)
    obs_dim = warmup["obs"].shape[-1]
    buf = TransitionBuffer(obs_dim, capacity=rounds * round_transitions + 4096)

    T0, E0 = warmup["obs"].shape[:2]
    for t in range(T0):
        buf.add_batch(
            warmup["obs"][t],
            warmup["next_obs"][t],
            warmup["act_idx"][t],
            warmup["act_vec"][t],
            warmup["rew"][t],
            warmup["done"][t],
        )

    model = StateDynamicsModel(obs_dim, mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    def _fit(n_updates: int) -> tuple[float, float]:
        model.train()
        dyn_losses, rew_losses = [], []
        for _ in range(n_updates):
            b = buf.sample(256, rng)
            p0, v0, u0, g0 = _obs_to_kin(b["obs"])
            p1, v1, _, _ = _obs_to_kin(b["next_obs"])
            p0_t = torch.as_tensor(p0, device=device)
            v0_t = torch.as_tensor(v0, device=device)
            u0_t = torch.as_tensor(u0, device=device)
            g0_t = torch.as_tensor(g0, device=device)
            p1_t = torch.as_tensor(p1, device=device)
            v1_t = torch.as_tensor(v1, device=device)
            o0_t = torch.as_tensor(b["obs"], device=device)
            a_t = torch.as_tensor(b["act_vec"], device=device)
            r_t = torch.as_tensor(b["rew"], device=device)
            alive = 1.0 - torch.as_tensor(b["done"], device=device)

            pn, vn = model.step_kin(p0_t, v0_t, u0_t, g0_t, a_t)
            loss_dyn = (((pn - p1_t).square().mean(-1) + (vn - v1_t).square().mean(-1)) * alive).mean()
            r_pred = model.predict_reward(o0_t, a_t)
            loss_rew = F.mse_loss(r_pred, r_t)
            loss = loss_dyn + 0.5 * loss_rew
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            dyn_losses.append(float(loss_dyn.item()))
            rew_losses.append(float(loss_rew.item()))
        model.eval()
        return float(np.mean(dyn_losses)), float(np.mean(rew_losses))

    dyn_loss, rew_loss = _fit(350)
    num_envs = 32
    steps_per_round = round_transitions // num_envs
    for r in range(1, rounds):
        with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed + 17 * r) as env:
            obs, _ = env.reset(seed + 17 * r)
            for _ in range(steps_per_round):
                a_idx, _ = plan_explicit_cem_mpc(model, obs, table_t, horizon=12, pop=48, elites=8, iters=2, device=device)
                eps = rng.random(num_envs) < 0.15
                if eps.any():
                    a_idx[eps] = rng.integers(0, len(table_np), size=int(eps.sum()))
                avec = table_np[a_idx]
                nxt, rew, term, trunc, _ = env.step(avec)
                buf.add_batch(obs, nxt, a_idx, avec, rew.astype(np.float32), term | trunc)
                obs = nxt
        dyn_loss, rew_loss = _fit(250)

    train_s = time.perf_counter() - t0
    ev = eval_policy_full_start(
        level,
        variant,
        lambda o: plan_explicit_cem_mpc(model, o, table_t, horizon=12, pop=48, elites=8, iters=2, device=device),
        table_np,
        seed=seed + 1000,
    )
    ev["train_wall_s"] = round(train_s, 3)
    ev["final_dyn_loss"] = round(dyn_loss, 5)
    ev["final_rew_loss"] = round(rew_loss, 5)
    ev["real_transitions"] = int(rounds * round_transitions)
    return ev


def train_and_eval_rssm(
    level: Path,
    variant: str,
    warmup: dict[str, np.ndarray],
    table_np: np.ndarray,
    *,
    seed: int,
    rounds: int,
    round_transitions: int,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 202)
    obs_dim = warmup["obs"].shape[-1]
    agent = WorldModelAgent((obs_dim,), len(table_np), device=str(device), seed=seed, horizon=10)
    buf = SequenceReplay((obs_dim,), capacity=rounds * round_transitions + 4096)

    T0, E0 = warmup["obs"].shape[:2]
    for e in range(E0):
        buf.add_episode_chunk(
            warmup["obs"][:, e],
            warmup["act_idx"][:, e],
            warmup["rew"][:, e],
            warmup["done"][:, e],
            warmup["is_first"][:, e],
        )

    last_metrics = {}
    for _ in range(180):
        last_metrics = agent.train_step(buf, batch_size=24, seq_len=16, train_policy=True)

    num_envs = 32
    steps_per_round = round_transitions // num_envs
    for r in range(1, rounds):
        with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed + 29 * r) as env:
            obs, _ = env.reset(seed + 29 * r)
            agent.reset_state(np.ones(num_envs, dtype=bool))
            is_first = np.ones(num_envs, dtype=bool)
            ep_obs, ep_act, ep_rew, ep_done, ep_first = [], [], [], [], []
            for _ in range(steps_per_round):
                a_idx = agent.act(obs, deterministic=False)
                nxt, rew, term, trunc, _ = env.step(table_np[a_idx])
                done = term | trunc
                ep_obs.append(obs.copy())
                ep_act.append(a_idx.copy())
                ep_rew.append(rew.astype(np.float32).copy())
                ep_done.append(done.copy())
                ep_first.append(is_first.copy())
                if done.any():
                    agent.reset_state(done)
                obs = nxt
                is_first = done.copy()
            ep_obs_a = np.stack(ep_obs, axis=0)
            ep_act_a = np.stack(ep_act, axis=0)
            ep_rew_a = np.stack(ep_rew, axis=0)
            ep_done_a = np.stack(ep_done, axis=0)
            ep_first_a = np.stack(ep_first, axis=0)
            for e in range(num_envs):
                buf.add_episode_chunk(ep_obs_a[:, e], ep_act_a[:, e], ep_rew_a[:, e], ep_done_a[:, e], ep_first_a[:, e])
        for _ in range(140):
            last_metrics = agent.train_step(buf, batch_size=24, seq_len=16, train_policy=True)

    train_s = time.perf_counter() - t0
    ev = eval_policy_full_start(
        level,
        variant,
        lambda o: (agent.act(o, deterministic=True), 0),
        table_np,
        seed=seed + 1000,
        reset_hook=agent.reset_state,
    )
    ev["train_wall_s"] = round(train_s, 3)
    ev["imagined_transitions"] = int(agent.imagined_transitions)
    ev["final_wm_loss"] = round(float(last_metrics.get("wm_loss", 0.0)), 5)
    ev["real_transitions"] = int(rounds * round_transitions)
    return ev


def train_and_eval_tdmpc2(
    level: Path,
    variant: str,
    warmup: dict[str, np.ndarray],
    table_np: np.ndarray,
    table_t: torch.Tensor,
    *,
    seed: int,
    rounds: int,
    round_transitions: int,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 303)
    obs_dim = warmup["obs"].shape[-1]
    buf = TransitionBuffer(obs_dim, capacity=rounds * round_transitions + 4096)

    T0, E0 = warmup["obs"].shape[:2]
    for t in range(T0):
        buf.add_batch(
            warmup["obs"][t],
            warmup["next_obs"][t],
            warmup["act_idx"][t],
            warmup["act_vec"][t],
            warmup["rew"][t],
            warmup["done"][t],
        )

    model = TDMPC2Lite(obs_dim, num_actions=len(table_np)).to(device)
    wm_params = (
        list(model.encoder.parameters())
        + list(model.dynamics.parameters())
        + list(model.reward_head.parameters())
        + list(model.q1.parameters())
        + list(model.q2.parameters())
    )
    wm_opt = torch.optim.AdamW(wm_params, lr=1e-3, weight_decay=1e-4)
    pi_opt = torch.optim.Adam(model.policy_prior.parameters(), lr=3e-4)

    def _fit(n_updates: int) -> tuple[float, float]:
        model.train()
        cons_l, q_l = [], []
        for _ in range(n_updates):
            b = buf.sample(256, rng)
            o = torch.as_tensor(b["obs"], device=device)
            no = torch.as_tensor(b["next_obs"], device=device)
            av = torch.as_tensor(b["act_vec"], device=device)
            r = torch.as_tensor(b["rew"], device=device)
            d = torch.as_tensor(b["done"], device=device)

            z = model.encode(o)
            z_pred = model.next_latent(z, av)
            with torch.no_grad():
                z_next_tgt = model.encode_target(no)
                next_logits = model.policy_prior(z_next_tgt)
                next_a = table_t[next_logits.argmax(dim=-1)]
                tq1, tq2 = model.q_values(z_next_tgt, next_a, target=True)
                y = r + 0.99 * (1.0 - d) * torch.minimum(tq1, tq2)

            loss_cons = F.mse_loss(z_pred, z_next_tgt)
            loss_rew = F.mse_loss(model.predict_reward(z, av), r)
            q1, q2 = model.q_values(z, av, target=False)
            loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            loss = 2.0 * loss_cons + 0.5 * loss_rew + 0.5 * loss_q

            wm_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 5.0)
            wm_opt.step()

            # Policy prior: distill softmax over latent Q(z, a) across all 21 actions
            z_det = z.detach()
            with torch.no_grad():
                B = z_det.shape[0]
                A = table_t.shape[0]
                z_exp = z_det.unsqueeze(1).expand(B, A, -1).reshape(B * A, -1)
                a_exp = table_t.unsqueeze(0).expand(B, A, -1).reshape(B * A, -1)
                aq1, aq2 = model.q_values(z_exp, a_exp, target=False)
                q_all = torch.minimum(aq1, aq2).view(B, A)
                tgt_pi = F.softmax(q_all * 2.0, dim=-1)
            logits = model.policy_prior(z_det)
            loss_pi = -(tgt_pi * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            pi_opt.zero_grad()
            loss_pi.backward()
            pi_opt.step()

            model.ema_update(tau=0.01)
            cons_l.append(float(loss_cons.item()))
            q_l.append(float(loss_q.item()))
        model.eval()
        return float(np.mean(cons_l)), float(np.mean(q_l))

    cons_loss, q_loss = _fit(350)
    num_envs = 32
    steps_per_round = round_transitions // num_envs
    for r in range(1, rounds):
        with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed + 41 * r) as env:
            obs, _ = env.reset(seed + 41 * r)
            for _ in range(steps_per_round):
                a_idx, _ = plan_tdmpc2_mppi(model, obs, table_t, horizon=8, pop=48, elites=8, iters=2, device=device)
                eps = rng.random(num_envs) < 0.15
                if eps.any():
                    a_idx[eps] = rng.integers(0, len(table_np), size=int(eps.sum()))
                avec = table_np[a_idx]
                nxt, rew, term, trunc, _ = env.step(avec)
                buf.add_batch(obs, nxt, a_idx, avec, rew.astype(np.float32), term | trunc)
                obs = nxt
        cons_loss, q_loss = _fit(250)

    train_s = time.perf_counter() - t0
    ev = eval_policy_full_start(
        level,
        variant,
        lambda o: plan_tdmpc2_mppi(model, o, table_t, horizon=8, pop=48, elites=8, iters=2, device=device),
        table_np,
        seed=seed + 1000,
    )
    ev["train_wall_s"] = round(train_s, 3)
    ev["final_latent_consistency_loss"] = round(cons_loss, 5)
    ev["final_q_loss"] = round(q_loss, 5)
    ev["real_transitions"] = int(rounds * round_transitions)
    return ev


def summarize_seeds(seed_rows: list[dict]) -> dict:
    progs = [r["mean_progress_m"] for r in seed_rows]
    maxes = [r["max_progress_m"] for r in seed_rows]
    lat = [r["mean_plan_ms_per_env"] for r in seed_rows]
    wt = [r["train_wall_s"] for r in seed_rows]
    return {
        "mean_progress_m": round(float(np.mean(progs)), 3),
        "std_progress_m": round(float(np.std(progs)), 3),
        "best_episode_m": round(float(np.max(maxes)), 3),
        "total_star_wins": int(sum(r["star_wins"] for r in seed_rows)),
        "mean_plan_ms_per_env": round(float(np.mean(lat)), 4),
        "mean_train_wall_s": round(float(np.mean(wt)), 2),
        "seeds": seed_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--round-transitions", type=int, default=8192)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "world_models_comparison_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table_np = action_table("compact21")[:, :5].astype(np.float32)
    table_t = torch.as_tensor(table_np, device=device)

    stages = [
        ("sweet_sweet_original", ROOT / "levels" / "sweet_sweet_original.json", ""),
        ("twisty_trials_original", ROOT / "levels" / "twisty_trials_original.json", "spinning_spinning"),
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "protocol": {
            "action_space": "compact21",
            "seeds": args.seeds,
            "rounds": args.rounds,
            "round_transitions": args.round_transitions,
            "total_real_transitions_per_seed": args.rounds * args.round_transitions,
            "eval_episodes_per_seed": 16,
            "eval_max_steps": 400,
            "eval_seed_offset": 1000,
        },
        "stages": {},
    }

    for name, level_path, variant in stages:
        print(f"\n=== WORLD MODELS BENCHMARK: {name} ({variant}) ===")
        per_model: dict[str, list[dict]] = {
            "random_floor": [],
            "mlp_cem_mpc": [],
            "pinn_cem_mpc": [],
            "rssm_dreamer": [],
            "tdmpc2_lite": [],
        }
        for seed in args.seeds:
            rng_eval = np.random.default_rng(seed + 1000)
            rf = eval_policy_full_start(
                level_path,
                variant,
                lambda o, r=rng_eval: (r.integers(0, len(table_np), size=len(o)), 0),
                table_np,
                seed=seed + 1000,
            )
            rf["train_wall_s"] = 0.0
            per_model["random_floor"].append(rf)

            warmup = collect_warmup(level_path, variant, args.round_transitions, seed, table_np)
            for key, fn in [
                ("mlp_cem_mpc", lambda: train_and_eval_explicit_wm("mlp", level_path, variant, warmup, table_np, table_t, seed=seed, rounds=args.rounds, round_transitions=args.round_transitions, device=device)),
                ("pinn_cem_mpc", lambda: train_and_eval_explicit_wm("pinn", level_path, variant, warmup, table_np, table_t, seed=seed, rounds=args.rounds, round_transitions=args.round_transitions, device=device)),
                ("rssm_dreamer", lambda: train_and_eval_rssm(level_path, variant, warmup, table_np, seed=seed, rounds=args.rounds, round_transitions=args.round_transitions, device=device)),
                ("tdmpc2_lite", lambda: train_and_eval_tdmpc2(level_path, variant, warmup, table_np, table_t, seed=seed, rounds=args.rounds, round_transitions=args.round_transitions, device=device)),
            ]:
                res = fn()
                per_model[key].append(res)
                print(
                    f"  [{name} s={seed}] {key:14s}: mean={res['mean_progress_m']:6.2f}m "
                    f"max={res['max_progress_m']:6.2f}m wins={res['star_wins']} "
                    f"plan={res['mean_plan_ms_per_env']:.3f}ms/env train={res['train_wall_s']:.1f}s"
                )

        report["stages"][name] = {k: summarize_seeds(v) for k, v in per_model.items()}
        ranking = sorted(
            [(k, report["stages"][name][k]["mean_progress_m"]) for k in per_model],
            key=lambda x: x[1],
            reverse=True,
        )
        report["stages"][name]["ranking_by_mean_progress_m"] = ranking
        print(f"  RANKING ({name}): {ranking}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
