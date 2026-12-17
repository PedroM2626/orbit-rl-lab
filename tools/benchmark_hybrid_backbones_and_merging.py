"""Benchmark Options 1, 2, and 3 on Genuine Super Mario Galaxy 1/2 Retail Stages.

1. Hybrid Continuous+Discrete Action Head (`hybrid_continuous`) vs `factorized` vs
   `flat:compact21` on genuine `sweet_sweet_original.json` (`scenario_1`) and
   `twisty_trials_original.json` (`spinning_spinning`), 3 seeds x 1,048,576 controls.
2. Backbone Architecture Benchmark (RL-Experiments-Lab) on genuine `sweet_sweet_original.json`:
   `mlp` vs `residual_ln_attn` vs `gru_recurrent` (vector+lidar, 1,048,576 controls/seed)
   and `impala_cnn_pixels` (native 3D Rust z-buffer 64x64 RGB pixels, 262,144 controls/seed).
3. Zero-Shot Transfer + Model Merging / MoE Gating (mujoco-walker Phase 3) across genuine
   `sweet_sweet_original.json` (`scenario_1`) and `twisty_trials_original.json`
   (`spinning_spinning` 1x <-> `double_time` 2x).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import (
    ActionHeadPolicy,
    compute_gae_truncated,
    controls_to_held,
)
from mario_rl.cross_project_protocol import action_collapse_metrics, bootstrap_ci, interquartile_mean
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import benchmark_rlops_and_lab_galaxy as rlops
import train_sunshine_secret_pure_rl as sun


# ---------------------------------------------------------------------------
# Option 2 Backbones: Residual+LN+Gated-Attention, GRU, and Native-3D Pixel CNN
# ---------------------------------------------------------------------------
class ResidualLNAttnPolicy(nn.Module):
    """Residual LayerNorm + Gated Feature-Attention Actor-Critic (compact21 head)."""

    def __init__(self, obs_dim: int, num_actions: int = 21, hidden: int = 256):
        super().__init__()
        self.head_type = "flat"
        self.joint_cardinality = num_actions
        self.inp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        # Gated feature self-attention block over 4 token groups of hidden/4
        self.n_tokens = 4
        self.tok_dim = hidden // 4
        self.qkv = nn.Linear(self.tok_dim, 3 * self.tok_dim)
        self.attn_proj = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.ln2 = nn.LayerNorm(hidden)
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        table = action_table("compact21")[:, :5]
        self.register_buffer("flat_table", torch.from_numpy(table.astype(np.float32)))

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(obs)
        b = h.shape[0]
        tok = h.view(b, self.n_tokens, self.tok_dim)
        q, k, v = self.qkv(tok).chunk(3, dim=-1)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.tok_dim), dim=-1)
        out = (att @ v).reshape(b, -1)
        h = self.ln1(h + self.attn_proj(out))
        h = self.ln2(h + self.ffn(h))
        return h, self.value_head(h).squeeze(-1)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        h, v = self.encode(obs)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        if deterministic:
            a = lp_all.argmax(dim=-1)
        else:
            g = -torch.empty_like(lp_all).exponential_().clamp_min(1e-20).log()
            a = (lp_all + g).argmax(dim=-1)
        lp = lp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        return a, lp, v, self.flat_table.index_select(0, a)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        h, v = self.encode(obs)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        probs = lp_all.exp()
        ent = -(probs * lp_all).sum(dim=-1)
        lp = lp_all.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent, v


class RecurrentGRUPolicy(nn.Module):
    """Recurrent GRU Actor-Critic (compact21 head) with persistent per-env hidden state."""

    def __init__(self, obs_dim: int, num_actions: int = 21, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.head_type = "flat"
        self.joint_cardinality = num_actions
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.gru = nn.GRUCell(hidden, hidden)
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        table = action_table("compact21")[:, :5]
        self.register_buffer("flat_table", torch.from_numpy(table.astype(np.float32)))

    def step_hidden(self, obs: torch.Tensor, hx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.gru(self.enc(obs), hx)
        return h, self.value_head(h).squeeze(-1)

    def act_with_hx(self, obs: torch.Tensor, hx: torch.Tensor, deterministic: bool = False):
        h, v = self.step_hidden(obs, hx)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        if deterministic:
            a = lp_all.argmax(dim=-1)
        else:
            g = -torch.empty_like(lp_all).exponential_().clamp_min(1e-20).log()
            a = (lp_all + g).argmax(dim=-1)
        lp = lp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        return a, lp, v, self.flat_table.index_select(0, a), h


class ImpalaCNNPolicy(nn.Module):
    """IMPALA-style ConvNet over native 3D Rust z-buffer 64x64 RGB pixels (compact21 head)."""

    def __init__(self, num_actions: int = 21, hidden: int = 256):
        super().__init__()
        self.head_type = "flat"
        self.joint_cardinality = num_actions
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        table = action_table("compact21")[:, :5]
        self.register_buffer("flat_table", torch.from_numpy(table.astype(np.float32)))

    def encode(self, rgb_chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(rgb_chw.float() / 255.0)
        return h, self.value_head(h).squeeze(-1)

    def act(self, rgb_chw: torch.Tensor, deterministic: bool = False):
        h, v = self.encode(rgb_chw)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        if deterministic:
            a = lp_all.argmax(dim=-1)
        else:
            g = -torch.empty_like(lp_all).exponential_().clamp_min(1e-20).log()
            a = (lp_all + g).argmax(dim=-1)
        lp = lp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        return a, lp, v, self.flat_table.index_select(0, a)

    def evaluate_actions(self, rgb_chw: torch.Tensor, actions: torch.Tensor):
        h, v = self.encode(rgb_chw)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        probs = lp_all.exp()
        ent = -(probs * lp_all).sum(dim=-1)
        lp = lp_all.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent, v


# ---------------------------------------------------------------------------
# Generic Vector GPU PPO Trainer (supports ActionHeadPolicy & ResidualLNAttnPolicy)
# ---------------------------------------------------------------------------
def train_vector_ppo(
    policy: nn.Module,
    level: Path,
    variant: str,
    seed: int,
    *,
    num_envs: int = 256,
    steps: int = 32,
    updates: int = 64,
    work_dir: Path,
) -> tuple[dict[str, object], tuple[torch.Tensor, torch.Tensor]]:
    device = next(policy.parameters()).device
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"vppo_{policy.head_type}_{seed}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

    obs_sum = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_sq = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_n = 0

    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    nxt_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    if policy.head_type == "factorized":
        act_buf = torch.empty((steps, num_envs, 4), dtype=torch.long, device=device)
    elif policy.head_type == "hybrid_continuous":
        act_buf = torch.empty((steps, num_envs, 5), dtype=torch.float32, device=device)
    else:
        act_buf = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)
    t_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def feat_gpu(raw, rays, sa):
        ang = sa[:, None] * clocks[None, :]
        clk = torch.cat([torch.sin(ang), torch.cos(ang), (sa / max(max_steps, 1))[:, None]], dim=-1)
        return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), clk], dim=-1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    closest_train = float("inf")
    train_wins = 0

    with GpuBatchEnv(derived, num_envs, chosen_var, seed) as env:
        env.reset(seed)
        env.sense_body(rays_np, 12.0, out=ray_buf)
        obs = feat_gpu(env.observations, ray_buf, t_steps)
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)

        for upd in range(updates):
            frac = 1.0 - upd / max(updates, 1)
            for pg in opt.param_groups:
                pg["lr"] = 3e-4 * max(frac, 0.05)

            for t in range(steps):
                obs_sum += obs.double().sum(dim=0)
                obs_sq += obs.double().square().sum(dim=0)
                obs_n += num_envs
                mean = (obs_sum / obs_n).float()
                std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                xn = ((obs - mean) / std).clamp(-10.0, 10.0)

                with torch.no_grad():
                    acts, lp, val, first = policy.act(xn, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, 2, seed=seed + upd * steps + t + 1
                )
                t_steps = t_steps + 2.0
                ended = term | trunc
                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = rew + 3.0 * (term & (~win_m)).float() - (trunc & (~term) & (~win_m)).float() + 0.1 * gain - dmg.float()
                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                closest_train = min(closest_train, float(landed.min().item()))
                train_wins += int(win_m.sum().item())

                env.sense_body(rays_np, 12.0, out=ray_buf)
                nxt_reached = feat_gpu(reached, ray_buf, t_steps)
                nxt_obs = feat_gpu(env.observations, ray_buf, torch.where(ended, torch.zeros_like(t_steps), t_steps))

                obs_buf[t] = xn
                nxt_buf[t] = ((nxt_reached - mean) / std).clamp(-10.0, 10.0)
                act_buf[t] = acts
                lp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = shaped
                term_buf[t] = term
                trunc_buf[t] = trunc

                t_steps = torch.where(ended, torch.zeros_like(t_steps), t_steps)
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)
                obs = nxt_obs

            with torch.no_grad():
                mean = (obs_sum / obs_n).float()
                std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                _, last_v = policy.encode(((obs - mean) / std).clamp(-10.0, 10.0))
                next_v = torch.empty_like(val_buf)
                next_v[:-1] = val_buf[1:]
                next_v[-1] = last_v
                _, tv = policy.encode(nxt_buf.reshape(-1, obs_dim))
                next_v = torch.where(trunc_buf & (~term_buf), tv.reshape(steps, num_envs), next_v)
                adv, ret = compute_gae_truncated(rew_buf, val_buf, next_v, term_buf, trunc_buf, gamma=0.995, lam=0.95)

            b_obs = obs_buf.reshape(-1, obs_dim)
            b_act = act_buf.reshape(-1, act_buf.shape[-1]) if act_buf.ndim == 3 else act_buf.reshape(-1)
            b_lp, b_val, b_adv, b_ret = lp_buf.reshape(-1), val_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

            for _ in range(3):
                for idx in torch.randperm(len(b_obs), device=device).split(2048):
                    nlp, ent, nv = policy.evaluate_actions(b_obs[idx], b_act[idx])
                    ratio = (nlp - b_lp[idx]).exp()
                    pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                    v_cl = b_val[idx] + (nv - b_val[idx]).clamp(-0.2, 0.2)
                    vf = 0.5 * torch.maximum((nv - b_ret[idx]).square(), (v_cl - b_ret[idx]).square()).mean()
                    loss = pg + 0.5 * vf - 0.01 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    controls = updates * steps * num_envs * 2
    mean = (obs_sum / obs_n).float()
    std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
    ev = eval_policy_strict(policy, (mean, std), level, chosen_var, goal_np, max_steps=max_steps, eval_seed=seed + 1000)
    return {
        "seed": seed,
        "controls": controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(controls / max(elapsed_s, 1e-6), 1),
        "train_native_wins": train_wins,
        "closest_train_m": round(closest_train, 3),
        "eval": ev,
    }, (mean, std)


@torch.no_grad()
def eval_policy_strict(
    policy: nn.Module,
    obs_norm: tuple[torch.Tensor, torch.Tensor],
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    max_steps: int,
    eval_seed: int,
    episodes: int = 16,
    max_decisions: int = 240,
) -> dict[str, object]:
    device = next(policy.parameters()).device
    policy.eval()
    mean, std = obs_norm[0].to(device), obs_norm[1].to(device)
    obs_samples = []
    best_dists = np.full(episodes, np.inf, dtype=np.float64)
    returns = np.zeros(episodes, dtype=np.float64)
    wins = 0
    done = np.zeros(episodes, dtype=bool)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        env.reset(eval_seed)
        feat = sun.Featurizer(episodes, max_steps)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for step in range(max_decisions):
            xn = ((torch.tensor(feat(env), dtype=torch.float32, device=device) - mean) / std).clamp(-10.0, 10.0)
            if step % 6 == 0 and len(obs_samples) < 32:
                obs_samples.append(xn.clone())
            _, _, _, ctrl_t = policy.act(xn, deterministic=True)
            ctrl = ctrl_t.cpu().numpy()
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, rew, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            returns[live] += rew[live]
            for idx in np.flatnonzero(live & (term | trunc)):
                if term[idx] and not trunc[idx] and env.state(int(idx)).get("success", False):
                    wins += 1
                done[idx] = True
            if done.all():
                break

    obs_mat = torch.cat(obs_samples, dim=0)
    _, _, _, c_real = policy.act(obs_mat, deterministic=True)
    perm = torch.roll(torch.arange(len(obs_mat), device=device), shifts=max(1, len(obs_mat) // 2))
    _, _, _, c_shuf = policy.act(obs_mat[perm], deterministic=True)
    flip_rate = float(((c_real - c_shuf).abs().max(dim=-1).values > 0.05).float().mean().item())
    return {
        "episodes": episodes,
        "wins": wins,
        "start_goal_dist_m": round(start_d, 3),
        "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
        "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
        "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        "mean_return": round(float(returns.mean()), 3),
        "obs_sensitivity_flip_rate": round(flip_rate, 4),
    }


def train_gru_ppo(
    level: Path, variant: str, seed: int, *, num_envs: int = 256, steps: int = 32, updates: int = 64, work_dir: Path
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"gru_{seed}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    pol = RecurrentGRUPolicy(obs_dim, 21, 256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

    obs_sum = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_sq = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_n = 0
    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    hx_buf = torch.empty((steps, num_envs, 256), dtype=torch.float32, device=device)
    act_buf = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)
    t_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def feat_gpu(raw, rays, sa):
        ang = sa[:, None] * clocks[None, :]
        clk = torch.cat([torch.sin(ang), torch.cos(ang), (sa / max(max_steps, 1))[:, None]], dim=-1)
        return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), clk], dim=-1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    closest_train = float("inf")

    with GpuBatchEnv(derived, num_envs, chosen_var, seed) as env:
        env.reset(seed)
        env.sense_body(rays_np, 12.0, out=ray_buf)
        obs = feat_gpu(env.observations, ray_buf, t_steps)
        hx = torch.zeros((num_envs, 256), dtype=torch.float32, device=device)
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)

        for upd in range(updates):
            for t in range(steps):
                obs_sum += obs.double().sum(dim=0)
                obs_sq += obs.double().square().sum(dim=0)
                obs_n += num_envs
                mean = (obs_sum / obs_n).float()
                std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                xn = ((obs - mean) / std).clamp(-10.0, 10.0)
                hx_buf[t] = hx
                with torch.no_grad():
                    acts, lp, val, first, hx_next = pol.act_with_hx(xn, hx, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, 2, seed=seed + upd * steps + t + 1
                )
                t_steps = t_steps + 2.0
                ended = term | trunc
                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = rew + 3.0 * (term & (~win_m)).float() - (trunc & (~term) & (~win_m)).float() + 0.1 * gain - dmg.float()
                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                closest_train = min(closest_train, float(landed.min().item()))
                env.sense_body(rays_np, 12.0, out=ray_buf)
                nxt_obs = feat_gpu(env.observations, ray_buf, torch.where(ended, torch.zeros_like(t_steps), t_steps))
                obs_buf[t], act_buf[t], lp_buf[t], val_buf[t], rew_buf[t], term_buf[t], trunc_buf[t] = (
                    xn, acts, lp, val, shaped, term, trunc
                )
                hx = torch.where(ended.unsqueeze(-1), torch.zeros_like(hx_next), hx_next)
                t_steps = torch.where(ended, torch.zeros_like(t_steps), t_steps)
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)
                obs = nxt_obs

            with torch.no_grad():
                mean = (obs_sum / obs_n).float()
                std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                _, last_v = pol.step_hidden(((obs - mean) / std).clamp(-10.0, 10.0), hx)
                next_v = torch.empty_like(val_buf)
                next_v[:-1] = val_buf[1:]
                next_v[-1] = last_v
                adv, ret = compute_gae_truncated(rew_buf, val_buf, next_v, term_buf, trunc_buf, gamma=0.995, lam=0.95)

            b_obs, b_hx, b_act, b_lp, b_val, b_adv, b_ret = (
                obs_buf.reshape(-1, obs_dim), hx_buf.reshape(-1, 256), act_buf.reshape(-1),
                lp_buf.reshape(-1), val_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1),
            )
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
            for _ in range(3):
                for idx in torch.randperm(len(b_obs), device=device).split(2048):
                    h_out, nv = pol.step_hidden(b_obs[idx], b_hx[idx])
                    lp_all = F.log_softmax(pol.policy_head(h_out), dim=-1)
                    probs = lp_all.exp()
                    ent = -(probs * lp_all).sum(dim=-1)
                    nlp = lp_all.gather(-1, b_act[idx].unsqueeze(-1)).squeeze(-1)
                    ratio = (nlp - b_lp[idx]).exp()
                    pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                    loss = pg + 0.5 * F.mse_loss(nv, b_ret[idx]) - 0.01 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    controls = updates * steps * num_envs * 2
    mean = (obs_sum / obs_n).float()
    std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()

    # Eval GRU with persistent hidden state
    pol.eval()
    eval_eps = 16
    best_dists = np.full(eval_eps, np.inf, dtype=np.float64)
    done = np.zeros(eval_eps, dtype=bool)
    with BatchEnv(level, variant=chosen_var, num_envs=eval_eps, seed=seed + 1000) as env:
        env.reset(seed + 1000)
        feat = sun.Featurizer(eval_eps, max_steps)
        hx_e = torch.zeros((eval_eps, 256), device=device)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(240):
            xn = ((torch.tensor(feat(env), dtype=torch.float32, device=device) - mean) / std).clamp(-10.0, 10.0)
            with torch.no_grad():
                _, _, _, ctrl_t, hx_e = pol.act_with_hx(xn, hx_e, deterministic=True)
            ctrl = ctrl_t.cpu().numpy()
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, _, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            done |= (term | trunc)
            if done.all():
                break

    return {
        "seed": seed,
        "controls": controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(controls / max(elapsed_s, 1e-6), 1),
        "closest_train_m": round(closest_train, 3),
        "eval": {
            "episodes": eval_eps,
            "start_goal_dist_m": round(start_d, 3),
            "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
            "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
            "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        },
    }


def train_pixel_cnn_ppo(
    level: Path, variant: str, seed: int, *, num_envs: int = 64, steps: int = 32, updates: int = 64, work_dir: Path
) -> dict[str, object]:
    """Native 3D Rust z-buffer 64x64 RGB IMPALA CNN PPO (262,144 controls/seed)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, _ = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"pix_{seed}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    pol = ImpalaCNNPolicy(21, 256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

    img_buf = torch.empty((steps, num_envs, 3, 64, 64), dtype=torch.uint8, device=device)
    act_buf = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    frame_gpu = torch.empty((num_envs, 64, 64, 3), dtype=torch.uint8, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    closest_train = float("inf")

    with GpuBatchEnv(derived, num_envs, chosen_var, seed) as env:
        env.reset(seed)
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)

        for upd in range(updates):
            for t in range(steps):
                env.render(width=64, height=64, channels=3, out=frame_gpu)
                chw = frame_gpu.permute(0, 3, 1, 2).contiguous()
                with torch.no_grad():
                    acts, lp, val, first = pol.act(chw, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, 2, seed=seed + upd * steps + t + 1
                )
                ended = term | trunc
                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = rew + 3.0 * (term & (~win_m)).float() - (trunc & (~term) & (~win_m)).float() + 0.1 * gain - dmg.float()
                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                closest_train = min(closest_train, float(landed.min().item()))
                img_buf[t], act_buf[t], lp_buf[t], val_buf[t], rew_buf[t], term_buf[t], trunc_buf[t] = (
                    chw, acts, lp, val, shaped, term, trunc
                )
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)

            with torch.no_grad():
                env.render(width=64, height=64, channels=3, out=frame_gpu)
                _, last_v = pol.encode(frame_gpu.permute(0, 3, 1, 2).contiguous())
                next_v = torch.empty_like(val_buf)
                next_v[:-1] = val_buf[1:]
                next_v[-1] = last_v
                adv, ret = compute_gae_truncated(rew_buf, val_buf, next_v, term_buf, trunc_buf, gamma=0.995, lam=0.95)

            b_img, b_act, b_lp, b_adv, b_ret = (
                img_buf.reshape(-1, 3, 64, 64), act_buf.reshape(-1), lp_buf.reshape(-1),
                adv.reshape(-1), ret.reshape(-1),
            )
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
            for _ in range(3):
                for idx in torch.randperm(len(b_img), device=device).split(512):
                    nlp, ent, nv = pol.evaluate_actions(b_img[idx], b_act[idx])
                    ratio = (nlp - b_lp[idx]).exp()
                    pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                    loss = pg + 0.5 * F.mse_loss(nv, b_ret[idx]) - 0.01 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    controls = updates * steps * num_envs * 2

    pol.eval()
    eval_eps = 16
    best_dists = np.full(eval_eps, np.inf, dtype=np.float64)
    done = np.zeros(eval_eps, dtype=bool)
    with BatchEnv(level, variant=chosen_var, num_envs=eval_eps, seed=seed + 1000) as env:
        env.reset(seed + 1000)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(240):
            rgb = env.render(width=64, height=64, channels=3)
            chw = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                _, _, _, ctrl_t = pol.act(chw, deterministic=True)
            ctrl = ctrl_t.cpu().numpy()
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, _, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            done |= (term | trunc)
            if done.all():
                break

    return {
        "seed": seed,
        "controls": controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(controls / max(elapsed_s, 1e-6), 1),
        "closest_train_m": round(closest_train, 3),
        "eval": {
            "episodes": eval_eps,
            "start_goal_dist_m": round(start_d, 3),
            "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
            "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
            "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        },
    }


# ---------------------------------------------------------------------------
# Option 3: Model Merging (Linear, Task Arithmetic) & MoE Gating
# ---------------------------------------------------------------------------
class MoEGatedPolicy(nn.Module):
    def __init__(self, pol_a: ActionHeadPolicy, pol_b: ActionHeadPolicy, obs_dim: int):
        super().__init__()
        self.pol_a = pol_a.eval()
        self.pol_b = pol_b.eval()
        for p in (*self.pol_a.parameters(), *self.pol_b.parameters()):
            p.requires_grad_(False)
        self.gate = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 2))
        self.head_type = "flat"
        self.joint_cardinality = 21

    def act_mixed(self, raw_obs: torch.Tensor, norm_a, norm_b, deterministic: bool = True):
        xa = ((raw_obs - norm_a[0]) / norm_a[1]).clamp(-10.0, 10.0)
        xb = ((raw_obs - norm_b[0]) / norm_b[1]).clamp(-10.0, 10.0)
        w = torch.softmax(self.gate(xa), dim=-1)  # [B, 2]
        ha, _ = self.pol_a.encode(xa)
        hb, _ = self.pol_b.encode(xb)
        pa = torch.softmax(self.pol_a.policy_head(ha), dim=-1)
        pb = torch.softmax(self.pol_b.policy_head(hb), dim=-1)
        pmix = w[:, 0:1] * pa + w[:, 1:2] * pb
        a = pmix.argmax(dim=-1)
        return self.pol_a.flat_table.index_select(0, a)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "galaxy_hybrid_backbones_merging_20261217.json")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sweet = ROOT / "levels" / "sweet_sweet_original.json"
    twisty = ROOT / "levels" / "twisty_trials_original.json"
    for f in (sweet, twisty):
        if not f.is_file():
            raise FileNotFoundError(f"Genuine retail level missing: {f}")

    def get_goal(lvl: Path, var: str) -> tuple[np.ndarray, int]:
        d = json.loads(lvl.read_text(encoding="utf-8-sig"))
        sel = next(v for v in d["variants"] if v["id"] == var)
        g = np.asarray(next(c["position"] for c in d["collectibles"] if c["id"] == sel["goal_star"]), dtype=np.float32)
        return g, int(d.get("max_steps", 2400))

    sweet_goal, sweet_ms = get_goal(sweet, "scenario_1")
    twisty_goal1, twisty_ms1 = get_goal(twisty, "spinning_spinning")
    twisty_goal2, twisty_ms2 = get_goal(twisty, "double_time")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "retail_local_only": True,
        "option1_hybrid_continuous_vs_discrete": {},
        "option2_backbone_architectures_sweet_sweet": {},
        "option3_zero_shot_and_model_merging": {},
    }

    with tempfile.TemporaryDirectory(prefix="orbit_adv_") as tmp:
        tmp_dir = Path(tmp)

        # === OPTION 1: Hybrid Continuous vs Factorized vs Flat Compact21 ===
        print("=== OPTION 1: Hybrid Continuous vs Factorized vs Flat on Genuine Sweet Sweet & Twisty Trials ===", flush=True)
        for lvl, var in ((sweet, "scenario_1"), (twisty, "spinning_spinning")):
            lvl_res = {}
            for head in ("flat", "factorized", "hybrid_continuous"):
                runs = []
                for s in args.seeds:
                    pol = ActionHeadPolicy(sun.FEATURE_DIM, head_type=head, flat_preset="compact21", hidden=256).to(device)
                    row, _ = train_vector_ppo(pol, lvl, var, s, updates=64, work_dir=tmp_dir)
                    runs.append(row)
                    print(
                        f"  [opt1] {lvl.name:28s} {head:18s} s={s} | {row['controls_per_sec']:7.0f} ctrl/s | "
                        f"prog={row['eval']['net_progress_m_mean']:5.2f}m | flip={row['eval']['obs_sensitivity_flip_rate']:.2f}",
                        flush=True,
                    )
                progs = [r["eval"]["net_progress_m_mean"] for r in runs]
                lvl_res[head] = {
                    "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in runs])), 1),
                    "net_progress_m_mean": round(float(np.mean(progs)), 3),
                    "net_progress_m_iqm": round(interquartile_mean(progs), 3),
                    "best_train_dist_m": round(min(r["closest_train_m"] for r in runs), 3),
                    "obs_sensitivity_flip_rate_mean": round(float(np.mean([r["eval"]["obs_sensitivity_flip_rate"] for r in runs])), 4),
                    "runs": runs,
                }
            report["option1_hybrid_continuous_vs_discrete"][f"{lvl.name}:{var}"] = lvl_res

        # === OPTION 2: Backbone Architectures on Genuine Sweet Sweet ===
        print("=== OPTION 2: Backbone Architectures (MLP vs Residual+LN+Attn vs GRU vs Pixel-IMPALA-CNN) ===", flush=True)
        # Reuse MLP (`flat` from Option 1)
        mlp_opt1 = report["option1_hybrid_continuous_vs_discrete"]["sweet_sweet_original.json:scenario_1"]["flat"]
        bb_res: dict[str, object] = {"mlp_vector_1m": mlp_opt1}

        for bb_name in ("residual_ln_attn_1m", "gru_recurrent_1m", "impala_cnn_pixels_262k"):
            runs = []
            for s in args.seeds:
                if bb_name == "residual_ln_attn_1m":
                    pol = ResidualLNAttnPolicy(sun.FEATURE_DIM, 21, 256).to(device)
                    row, _ = train_vector_ppo(pol, sweet, "scenario_1", s, updates=64, work_dir=tmp_dir)
                elif bb_name == "gru_recurrent_1m":
                    row = train_gru_ppo(sweet, "scenario_1", s, updates=64, work_dir=tmp_dir)
                else:
                    row = train_pixel_cnn_ppo(sweet, "scenario_1", s, num_envs=64, steps=32, updates=64, work_dir=tmp_dir)
                runs.append(row)
                print(
                    f"  [opt2] {bb_name:24s} s={s} | {row['controls_per_sec']:7.0f} ctrl/s | "
                    f"prog={row['eval']['net_progress_m_mean']:5.2f}m | best_train={row['closest_train_m']:.1f}m",
                    flush=True,
                )
            progs = [r["eval"]["net_progress_m_mean"] for r in runs]
            bb_res[bb_name] = {
                "controls_per_seed": runs[0]["controls"],
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in runs])), 1),
                "net_progress_m_mean": round(float(np.mean(progs)), 3),
                "net_progress_m_iqm": round(interquartile_mean(progs), 3),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in runs), 3),
                "runs": runs,
            }
        report["option2_backbone_architectures_sweet_sweet"] = bb_res

        # === OPTION 3: Zero-Shot Transfer + Model Merging / MoE (mujoco-walker Phase 3) ===
        print("=== OPTION 3: Zero-Shot Transfer + Linear/Task-Arithmetic Merging + MoE Gating ===", flush=True)
        torch.manual_seed(42)
        base_init = ActionHeadPolicy(sun.FEATURE_DIM, head_type="flat", flat_preset="compact21", hidden=256).to(device)
        sd_init = deepcopy(base_init.state_dict())

        pol_a = ActionHeadPolicy(sun.FEATURE_DIM, head_type="flat", flat_preset="compact21", hidden=256).to(device)
        pol_a.load_state_dict(sd_init)
        _, norm_a = train_vector_ppo(pol_a, sweet, "scenario_1", 42, updates=64, work_dir=tmp_dir)

        pol_b = ActionHeadPolicy(sun.FEATURE_DIM, head_type="flat", flat_preset="compact21", hidden=256).to(device)
        pol_b.load_state_dict(sd_init)
        _, norm_b = train_vector_ppo(pol_b, twisty, "spinning_spinning", 42, updates=64, work_dir=tmp_dir)

        norm_avg = (0.5 * (norm_a[0] + norm_b[0]), 0.5 * (norm_a[1] + norm_b[1]))

        # Linear Merge: 0.5 A + 0.5 B
        pol_lin = ActionHeadPolicy(sun.FEATURE_DIM, head_type="flat", flat_preset="compact21", hidden=256).to(device)
        sd_a, sd_b = pol_a.state_dict(), pol_b.state_dict()
        pol_lin.load_state_dict({k: 0.5 * sd_a[k] + 0.5 * sd_b[k] if sd_a[k].is_floating_point() else sd_a[k] for k in sd_a})

        # Task Arithmetic: init + 0.75*(A - init) + 0.75*(B - init)
        pol_ta = ActionHeadPolicy(sun.FEATURE_DIM, head_type="flat", flat_preset="compact21", hidden=256).to(device)
        pol_ta.load_state_dict({
            k: (sd_init[k] + 0.75 * (sd_a[k] - sd_init[k]) + 0.75 * (sd_b[k] - sd_init[k])) if sd_a[k].is_floating_point() else sd_a[k]
            for k in sd_a
        })

        # Learned MoE Gate trained on 2,048 genuine states from Sweet Sweet + 2,048 from Twisty Trials
        moe = MoEGatedPolicy(pol_a, pol_b, sun.FEATURE_DIM).to(device)
        def sample_states(lvl, var, ms, n_s=2048):
            out_s = []
            with BatchEnv(lvl, variant=var, num_envs=32, seed=99) as env:
                env.reset(99)
                feat = sun.Featurizer(32, ms)
                table = action_table("compact21")[:, :5].astype(np.float32)
                rng = np.random.default_rng(99)
                for _ in range(n_s // 32):
                    out_s.append(feat(env).copy())
                    a = rng.integers(0, len(table), size=32)
                    c = table[a]
                    h = c.copy(); h[:, [2, 4]] = 0.0
                    env.step_repeat(c, h, 2)
            return torch.tensor(np.concatenate(out_s, axis=0), dtype=torch.float32, device=device)

        s_a = sample_states(sweet, "scenario_1", sweet_ms, 2048)
        s_b = sample_states(twisty, "spinning_spinning", twisty_ms1, 2048)
        x_gate = ((torch.cat([s_a, s_b], dim=0) - norm_a[0]) / norm_a[1]).clamp(-10.0, 10.0)
        y_gate = torch.cat([torch.zeros(len(s_a), dtype=torch.long, device=device), torch.ones(len(s_b), dtype=torch.long, device=device)])
        opt_g = torch.optim.Adam(moe.gate.parameters(), lr=3e-3)
        for _ in range(40):
            for idx in torch.randperm(len(x_gate), device=device).split(256):
                loss_g = F.cross_entropy(moe.gate(x_gate[idx]), y_gate[idx])
                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                opt_g.step()
        gate_acc = float((moe.gate(x_gate).argmax(dim=-1) == y_gate).float().mean().item())

        @torch.no_grad()
        def eval_moe(lvl, var, goal_np, ms):
            eval_eps = 16
            best_dists = np.full(eval_eps, np.inf, dtype=np.float64)
            done = np.zeros(eval_eps, dtype=bool)
            with BatchEnv(lvl, variant=var, num_envs=eval_eps, seed=1042) as env:
                env.reset(1042)
                feat = sun.Featurizer(eval_eps, ms)
                pos0 = env.observations[:, :3] * 50.0
                start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
                best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
                for _ in range(240):
                    raw_f = torch.tensor(feat(env), dtype=torch.float32, device=device)
                    ctrl = moe.act_mixed(raw_f, norm_a, norm_b).cpu().numpy()
                    held = ctrl.copy(); held[:, [2, 4]] = 0.0
                    _, _, term, trunc, _ = env.step_repeat(ctrl, held, 2)
                    live = ~done
                    pos = env.observations[:, :3] * 50.0
                    best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
                    done |= (term | trunc)
                    if done.all():
                        break
            return {
                "start_goal_dist_m": round(start_d, 3),
                "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
                "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
            }

        opt3 = {
            "moe_gate_domain_accuracy": round(gate_acc, 4),
            "specialist_sweet_sweet": {
                "on_sweet_sweet": eval_policy_strict(pol_a, norm_a, sweet, "scenario_1", sweet_goal, max_steps=sweet_ms, eval_seed=1042),
                "on_twisty_1x_zeroshot": eval_policy_strict(pol_a, norm_a, twisty, "spinning_spinning", twisty_goal1, max_steps=twisty_ms1, eval_seed=1042),
            },
            "specialist_twisty_1x": {
                "on_twisty_1x": eval_policy_strict(pol_b, norm_b, twisty, "spinning_spinning", twisty_goal1, max_steps=twisty_ms1, eval_seed=1042),
                "on_twisty_2x_double_time_zeroshot": eval_policy_strict(pol_b, norm_b, twisty, "double_time", twisty_goal2, max_steps=twisty_ms2, eval_seed=1042),
                "on_sweet_sweet_zeroshot": eval_policy_strict(pol_b, norm_b, sweet, "scenario_1", sweet_goal, max_steps=sweet_ms, eval_seed=1042),
            },
            "linear_merge_50_50": {
                "on_sweet_sweet": eval_policy_strict(pol_lin, norm_avg, sweet, "scenario_1", sweet_goal, max_steps=sweet_ms, eval_seed=1042),
                "on_twisty_1x": eval_policy_strict(pol_lin, norm_avg, twisty, "spinning_spinning", twisty_goal1, max_steps=twisty_ms1, eval_seed=1042),
            },
            "task_arithmetic_075": {
                "on_sweet_sweet": eval_policy_strict(pol_ta, norm_avg, sweet, "scenario_1", sweet_goal, max_steps=sweet_ms, eval_seed=1042),
                "on_twisty_1x": eval_policy_strict(pol_ta, norm_avg, twisty, "spinning_spinning", twisty_goal1, max_steps=twisty_ms1, eval_seed=1042),
            },
            "moe_gated": {
                "on_sweet_sweet": eval_moe(sweet, "scenario_1", sweet_goal, sweet_ms),
                "on_twisty_1x": eval_moe(twisty, "spinning_spinning", twisty_goal1, twisty_ms1),
            },
        }
        report["option3_zero_shot_and_model_merging"] = opt3
        print("  [opt3] Summary:", {
            k: {sk: sv["net_progress_m_mean"] for sk, sv in v.items()}
            for k, v in opt3.items() if isinstance(v, dict)
        }, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Options 1-3 report to {args.out}")


if __name__ == "__main__":
    main()
