"""RLOps Factorial Ablation, Observation-Sensitivity Audit, OpenAI-ES vs PPO vs BTR,
and Thought-by-Thought 3D Dashboard on Genuine Super Mario Galaxy Retail Stages.

Synthesizes experimental protocols from:
  - PedroM2626/rlops-experiments (single-delta PPO ablations, Mann-Whitney U, Levene,
    Bonferroni corrections, and antithetic OpenAI-ES neuroevolution)
  - PedroM2626/RL-Experiments-Lab (explicit random_floor, observation-sensitivity /
    policy-saturation audit, and thought-by-thought live agent dashboard GIF)
  - PedroM2626/nsmbds-rl (cross-paradigm model-free vs neuroevolution vs model-based
    evaluation on genuine Nintendo stages)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import (
    ActionHeadPolicy,
    compute_gae_truncated,
    controls_to_held,
    decode_controls,
)
from mario_rl.cross_project_protocol import action_collapse_metrics, bootstrap_ci, interquartile_mean
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import benchmark_ppo_vs_btr_fair as fair_btr
import train_sunshine_secret_pure_rl as sun


# ---------------------------------------------------------------------------
# Pure-NumPy exact/asymptotic statistical tests (no scipy dependency required)
# ---------------------------------------------------------------------------
def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def mann_whitney_u_test(a: list[float], b: list[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U test with tie correction (normal approximation)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = len(xa), len(xb)
    if na == 0 or nb == 0:
        return {"u": 0.0, "z": 0.0, "p_value": 1.0}
    combined = np.concatenate([xa, xb])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(na + nb, dtype=np.float64)
    i = 0
    tie_sum = 0.0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and combined[order[j]] == combined[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t**3 - t
        i = j
    ra = float(ranks[:na].sum())
    u1 = ra - na * (na + 1) / 2.0
    u2 = na * nb - u1
    u = min(u1, u2)
    mu = na * nb / 2.0
    n_tot = na + nb
    var = (na * nb / 12.0) * ((n_tot + 1.0) - tie_sum / max(n_tot * (n_tot - 1.0), 1.0))
    if var <= 1e-12:
        return {"u": round(u, 4), "z": 0.0, "p_value": 1.0}
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    p = min(1.0, max(0.0, 2.0 * _norm_sf(max(z, 0.0))))
    return {"u": round(u, 4), "z": round(z, 4), "p_value": round(p, 6)}


def levene_test(a: list[float], b: list[float]) -> dict[str, float]:
    """Brown-Forsythe (median-centered Levene) variance homogeneity F-statistic."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    za = np.abs(xa - np.median(xa))
    zb = np.abs(xb - np.median(xb))
    n1, n2 = len(za), len(zb)
    if n1 < 2 or n2 < 2:
        return {"f_stat": 0.0, "std_a": float(np.std(xa)), "std_b": float(np.std(xb))}
    all_z = np.concatenate([za, zb])
    gm = float(all_z.mean())
    ss_between = n1 * (float(za.mean()) - gm) ** 2 + n2 * (float(zb.mean()) - gm) ** 2
    ss_within = float(((za - za.mean()) ** 2).sum() + ((zb - zb.mean()) ** 2).sum())
    df2 = n1 + n2 - 2
    f_stat = (ss_between / 1.0) / max(ss_within / max(df2, 1), 1e-12)
    return {
        "f_stat": round(float(f_stat), 4),
        "std_a": round(float(np.std(xa)), 4),
        "std_b": round(float(np.std(xb)), 4),
    }


# ---------------------------------------------------------------------------
# Observation-sensitivity & policy-saturation audit (RL-Experiments-Lab)
# ---------------------------------------------------------------------------
@torch.no_grad()
def audit_policy_observation_sensitivity(
    policy: ActionHeadPolicy,
    obs_norm: torch.Tensor,
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    max_steps: int,
    eval_seed: int,
    episodes: int = 16,
    max_decisions: int = 240,
) -> dict[str, object]:
    """Measure genuine unseen-seed progress + action_flip_rate under shuffled observations."""
    device = next(policy.parameters()).device
    policy.eval()
    mean = obs_norm[0].to(device)
    std = obs_norm[1].to(device)
    table_np = action_table("compact21")[:, :5].astype(np.float32) if policy.head_type == "flat" else None

    obs_samples = []
    act_counts = np.zeros(policy.joint_cardinality, dtype=np.int64)
    start_d = None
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
            raw_f = torch.tensor(feat(env), dtype=torch.float32, device=device)
            xn = ((raw_f - mean) / std).clamp(-10.0, 10.0)
            if step % 6 == 0 and len(obs_samples) < 32:
                obs_samples.append(xn.clone())
            acts, _, _, ctrl_t = policy.act(xn, deterministic=True)
            ctrl = ctrl_t.cpu().numpy()
            if policy.head_type == "factorized":
                joint = (
                    acts[:, 0] * 8 + acts[:, 1] * 4 + acts[:, 2] * 2 + acts[:, 3]
                ).cpu().numpy()
            else:
                joint = acts.cpu().numpy()
            live = ~done
            for j in joint[live]:
                act_counts[int(j)] += 1
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, rew, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            returns[live] += rew[live]
            ended = live & (term | trunc)
            for idx in np.flatnonzero(ended):
                if term[idx] and not trunc[idx] and env.state(int(idx)).get("success", False):
                    wins += 1
                done[idx] = True
            if done.all():
                break

    # Observation-sensitivity test: shuffle observations across batch and measure greedy action flip rate
    obs_mat = torch.cat(obs_samples, dim=0)
    a_real, _, _, _ = policy.act(obs_mat, deterministic=True)
    perm = torch.roll(torch.arange(len(obs_mat), device=device), shifts=max(1, len(obs_mat) // 2))
    a_shuf, _, _, _ = policy.act(obs_mat[perm], deterministic=True)
    if a_real.ndim == 2:
        flips = (a_real != a_shuf).any(dim=-1).float().mean().item()
    else:
        flips = (a_real != a_shuf).float().mean().item()

    collapse = action_collapse_metrics(act_counts, policy.joint_cardinality)
    return {
        "episodes": episodes,
        "wins": wins,
        "success_rate": round(wins / max(episodes, 1), 4),
        "start_goal_dist_m": round(start_d, 3),
        "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
        "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
        "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        "mean_return": round(float(returns.mean()), 3),
        "obs_sensitivity_flip_rate": round(float(flips), 4),
        "action_collapse": collapse,
    }


def evaluate_random_floor(
    level: Path, variant: str, goal_np: np.ndarray, *, episodes: int = 32, max_decisions: int = 240, seed: int = 1042
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    table = action_table("compact21")[:, :5].astype(np.float32)
    best_dists = np.full(episodes, np.inf, dtype=np.float64)
    returns = np.zeros(episodes, dtype=np.float64)
    wins = 0
    done = np.zeros(episodes, dtype=bool)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(max_decisions):
            acts = rng.integers(0, len(table), size=episodes)
            ctrl = table[acts]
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
    return {
        "episodes": episodes,
        "wins": wins,
        "success_rate": round(wins / episodes, 4),
        "start_goal_dist_m": round(start_d, 3),
        "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
        "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
        "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        "mean_return": round(float(returns.mean()), 3),
    }


# ---------------------------------------------------------------------------
# Single-delta GPU PPO runner (rlops-experiments Phase 2)
# ---------------------------------------------------------------------------
def train_ppo_delta(
    level: Path,
    variant: str,
    seed: int,
    *,
    head_type: str = "factorized",
    trunc_bootstrap: bool = True,
    value_clip: bool = True,
    lr_anneal: bool = True,
    num_envs: int = 256,
    steps: int = 32,
    updates: int = 64,
    work_dir: Path,
) -> tuple[dict[str, object], ActionHeadPolicy, tuple[torch.Tensor, torch.Tensor]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"ppo_{head_type}_{seed}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    policy = ActionHeadPolicy(
        obs_dim, head_type=head_type, flat_preset="compact21", hidden=256
    ).to(device)
    base_lr = 3e-4
    opt = torch.optim.Adam(policy.parameters(), lr=base_lr, eps=1e-5)

    obs_sum = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_sq = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_n = 0

    rays_np = sun.RAYS.astype(np.float32)
    table_t = torch.tensor(action_table("compact21")[:, :5], dtype=torch.float32, device=device)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    next_obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_shape = (steps, num_envs, 4) if head_type == "factorized" else (steps, num_envs)
    act_buf = torch.empty(act_shape, dtype=torch.long, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)

    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)
    t_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def feat_gpu(raw: torch.Tensor, rays: torch.Tensor, step_arr: torch.Tensor) -> torch.Tensor:
        ang = step_arr[:, None] * clocks[None, :]
        clk = torch.cat([torch.sin(ang), torch.cos(ang), (step_arr / max(max_steps, 1))[:, None]], dim=-1)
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
            if lr_anneal:
                frac = 1.0 - upd / max(updates, 1)
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * max(frac, 0.05)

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
                pos = reached[:, :3] * 50.0
                dist = torch.linalg.vector_norm(pos - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = (
                    rew
                    + 3.0 * (term & (~win_m)).float()
                    - (trunc & (~term) & (~win_m)).float()
                    + 0.1 * gain
                    - dmg.float()
                )
                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                closest_train = min(closest_train, float(landed.min().item()))
                train_wins += int(win_m.sum().item())

                env.sense_body(rays_np, 12.0, out=ray_buf)
                nxt_reached = feat_gpu(reached, ray_buf, t_steps)
                nxt_obs = feat_gpu(env.observations, ray_buf, torch.where(ended, torch.zeros_like(t_steps), t_steps))

                obs_buf[t] = xn
                next_obs_buf[t] = ((nxt_reached - mean) / std).clamp(-10.0, 10.0)
                act_buf[t] = acts
                lp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = shaped
                term_buf[t] = term
                trunc_buf[t] = trunc

                t_steps = torch.where(ended, torch.zeros_like(t_steps), t_steps)
                reset_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
                best_dist = torch.where(ended, reset_dist, landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)
                obs = nxt_obs

            with torch.no_grad():
                mean = (obs_sum / obs_n).float()
                std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                _, last_v = policy.encode(((obs - mean) / std).clamp(-10.0, 10.0))
                next_v = torch.empty_like(val_buf)
                next_v[:-1] = val_buf[1:]
                next_v[-1] = last_v
                if trunc_bootstrap:
                    _, trunc_v_flat = policy.encode(next_obs_buf.reshape(-1, obs_dim))
                    trunc_v = trunc_v_flat.reshape(steps, num_envs)
                    next_v = torch.where(trunc_buf & (~term_buf), trunc_v, next_v)
                adv, ret = compute_gae_truncated(
                    rew_buf,
                    val_buf,
                    next_v,
                    term_buf if trunc_bootstrap else (term_buf | trunc_buf),
                    trunc_buf if trunc_bootstrap else torch.zeros_like(trunc_buf),
                    gamma=0.995,
                    lam=0.95,
                )

            b_obs = obs_buf.reshape(-1, obs_dim)
            b_act = act_buf.reshape(-1, 4) if head_type == "factorized" else act_buf.reshape(-1)
            b_lp = lp_buf.reshape(-1)
            b_val = val_buf.reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = ret.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

            n_tot = len(b_obs)
            for _ in range(3):
                perm = torch.randperm(n_tot, device=device)
                for idx in perm.split(2048):
                    new_lp, ent, new_v = policy.evaluate_actions(b_obs[idx], b_act[idx])
                    ratio = (new_lp - b_lp[idx]).exp()
                    pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                    if value_clip:
                        v_cl = b_val[idx] + (new_v - b_val[idx]).clamp(-0.2, 0.2)
                        vf = 0.5 * torch.maximum((new_v - b_ret[idx]).square(), (v_cl - b_ret[idx]).square()).mean()
                    else:
                        vf = 0.5 * (new_v - b_ret[idx]).square().mean()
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
    audit = audit_policy_observation_sensitivity(
        policy, (mean, std), level, chosen_var, goal_np, max_steps=max_steps, eval_seed=seed + 1000
    )
    row = {
        "seed": seed,
        "controls": controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(controls / max(elapsed_s, 1e-6), 1),
        "train_native_wins": train_wins,
        "closest_train_m": round(closest_train, 3),
        "eval_audit": audit,
    }
    return row, policy, (mean, std)


# ---------------------------------------------------------------------------
# Antithetic OpenAI-ES on GpuBatchEnv (rlops-experiments)
# ---------------------------------------------------------------------------
@torch.no_grad()
def train_openai_es_gpu(
    level: Path,
    variant: str,
    seed: int,
    *,
    budget_controls: int = 1048576,
    pop_size: int = 64,
    horizon_decisions: int = 128,
    sigma: float = 0.08,
    lr: float = 0.03,
    work_dir: Path,
) -> dict[str, object]:
    """Antithetic OpenAI-ES with rank-centered fitness shaping on GpuBatchEnv."""
    assert pop_size % 2 == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"es_{seed}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    # Compact linear-residual factorized actor (9 + 2 + 2 + 2 = 15 logits) for high-dim ES stability
    hidden = 64
    w1 = torch.randn(obs_dim, hidden, device=device) * (1.0 / math.sqrt(obs_dim))
    b1 = torch.zeros(hidden, device=device)
    w2 = torch.randn(hidden, 15, device=device) * (1.0 / math.sqrt(hidden))
    b2 = torch.zeros(15, device=device)
    theta = torch.cat([w1.reshape(-1), b1, w2.reshape(-1), b2])
    n_params = len(theta)

    def unpack(vec: torch.Tensor):
        i0 = obs_dim * hidden
        i1 = i0 + hidden
        i2 = i1 + hidden * 15
        return (
            vec[:i0].reshape(obs_dim, hidden),
            vec[i0:i1],
            vec[i1:i2].reshape(hidden, 15),
            vec[i2:],
        )

    generations = max(1, budget_controls // (pop_size * horizon_decisions * 2))
    actual_controls = generations * pop_size * horizon_decisions * 2
    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((pop_size, len(rays_np)), dtype=torch.float32, device=device)
    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)
    half = pop_size // 2

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_dist_ever = float("inf")
    wins_total = 0

    with GpuBatchEnv(derived, pop_size, chosen_var, seed) as env:
        for gen in range(generations):
            eps_half = torch.randn(half, n_params, device=device)
            eps = torch.cat([eps_half, -eps_half], dim=0)
            pop_theta = theta.unsqueeze(0) + sigma * eps

            i0 = obs_dim * hidden
            i1 = i0 + hidden
            i2 = i1 + hidden * 15
            W1 = pop_theta[:, :i0].reshape(pop_size, obs_dim, hidden)
            B1 = pop_theta[:, i0:i1]
            W2 = pop_theta[:, i1:i2].reshape(pop_size, hidden, 15)
            B2 = pop_theta[:, i2:]

            env.reset(seed + gen * 31)
            pos0 = env.observations[:, :3] * 50.0
            start_dist = torch.linalg.vector_norm(pos0 - goal_t, dim=-1)
            best_d = start_dist.clone()
            alive = torch.ones(pop_size, dtype=torch.bool, device=device)
            fit = torch.zeros(pop_size, dtype=torch.float32, device=device)

            for step in range(horizon_decisions):
                env.sense_body(rays_np, 12.0, out=ray_buf)
                t_val = torch.full((pop_size, 1), float(step * 2), device=device)
                ang = t_val * clocks[None, :]
                clk = torch.cat([torch.sin(ang), torch.cos(ang), t_val / max(max_steps, 1)], dim=-1)
                x = torch.cat([env.observations, (ray_buf / 12.0).clamp(0.0, 1.0), clk], dim=-1).clamp(-10.0, 10.0)

                h = torch.tanh(torch.bmm(x.unsqueeze(1), W1).squeeze(1) + B1)
                logits = torch.bmm(h.unsqueeze(1), W2).squeeze(1) + B2
                d_idx = logits[:, :9].argmax(dim=-1)
                j_idx = (logits[:, 9:11].argmax(dim=-1))
                c_idx = (logits[:, 11:13].argmax(dim=-1))
                s_idx = (logits[:, 13:15].argmax(dim=-1))
                acts = torch.stack([d_idx, j_idx, c_idx, s_idx], dim=-1)
                first = decode_controls(acts, "factorized", control_width=5)
                held = controls_to_held(first)
                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, 2, seed=seed + gen * 1000 + step
                )
                pos = reached[:, :3] * 50.0
                dist = torch.linalg.vector_norm(pos - goal_t, dim=-1)
                grounded = alive & (~(term | trunc)) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_d - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                best_d = torch.where(grounded, torch.minimum(best_d, dist), best_d)
                fit = fit + torch.where(alive, gain + 0.1 * rew, torch.zeros_like(rew))
                wins_total += int((alive & term & (~trunc) & success).sum().item())
                alive = alive & (~(term | trunc))
                if not alive.any():
                    break

            best_dist_ever = min(best_dist_ever, float(best_d.min().item()))
            # Rank-centered fitness shaping in [-0.5, 0.5]
            order = torch.argsort(fit)
            ranks = torch.empty_like(fit)
            ranks[order] = torch.linspace(-0.5, 0.5, pop_size, device=device)
            grad = (ranks.unsqueeze(1) * eps).mean(dim=0) / sigma
            theta = theta + lr * grad

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    # Strict unseen-seed evaluation of final theta
    mw1, mb1, mw2, mb2 = unpack(theta)
    eval_eps = 16
    best_dists = np.full(eval_eps, np.inf, dtype=np.float64)
    returns = np.zeros(eval_eps, dtype=np.float64)
    eval_wins = 0
    done = np.zeros(eval_eps, dtype=bool)
    with BatchEnv(level, variant=chosen_var, num_envs=eval_eps, seed=seed + 1000) as env:
        env.reset(seed + 1000)
        feat = sun.Featurizer(eval_eps, max_steps)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(240):
            x = torch.tensor(feat(env), dtype=torch.float32, device=device).clamp(-10.0, 10.0)
            logits = torch.tanh(x @ mw1 + mb1) @ mw2 + mb2
            acts = torch.stack([
                logits[:, :9].argmax(dim=-1),
                logits[:, 9:11].argmax(dim=-1),
                logits[:, 11:13].argmax(dim=-1),
                logits[:, 13:15].argmax(dim=-1),
            ], dim=-1)
            ctrl = decode_controls(acts, "factorized", control_width=5).cpu().numpy()
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, rew, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            returns[live] += rew[live]
            for idx in np.flatnonzero(live & (term | trunc)):
                if term[idx] and not trunc[idx] and env.state(int(idx)).get("success", False):
                    eval_wins += 1
                done[idx] = True
            if done.all():
                break

    return {
        "arm": "openai_es:factorized",
        "family": "neuroevolution_es",
        "seed": seed,
        "controls": actual_controls,
        "generations": generations,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(actual_controls / max(elapsed_s, 1e-6), 1),
        "train_native_wins": wins_total,
        "closest_train_m": round(best_dist_ever, 3),
        "eval_audit": {
            "episodes": eval_eps,
            "wins": eval_wins,
            "success_rate": round(eval_wins / eval_eps, 4),
            "start_goal_dist_m": round(start_d, 3),
            "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
            "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
            "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
            "mean_return": round(float(returns.mean()), 3),
        },
    }


# ---------------------------------------------------------------------------
# Thought-by-Thought 3D Agent Dashboard GIF (RL-Experiments-Lab)
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_thought_dashboard_gif(
    policy: ActionHeadPolicy,
    obs_norm: tuple[torch.Tensor, torch.Tensor],
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    max_steps: int,
    out_gif: Path,
    snapshot_path: Path,
    max_decisions: int = 120,
    stride: int = 2,
    seed: int = 1042,
) -> dict[str, object]:
    """Render side-by-side 3D native chase-camera frame + live V(s) & top-6 action panel."""
    device = next(policy.parameters()).device
    policy.eval()
    mean, std = obs_norm[0].to(device), obs_norm[1].to(device)
    dir_names = ["Idle", "Fwd", "FwdR", "Right", "BackR", "Back", "BackL", "Left", "FwdL"]

    frames = []
    v_hist: list[float] = []
    prog_hist: list[float] = []
    with BatchEnv(level, variant=variant, num_envs=1, seed=seed) as env:
        env.reset(seed)
        feat = sun.Featurizer(1, max_steps)
        start_d = float(np.linalg.norm(env.observations[0, :3] * 50.0 - goal_np))
        best_d = start_d
        for step in range(1, max_decisions + 1):
            xn = ((torch.tensor(feat(env), dtype=torch.float32, device=device) - mean) / std).clamp(-10.0, 10.0)
            h_lat, val_t = policy.encode(xn)
            v_val = float(val_t[0].item())
            v_hist.append(v_val)
            # Top-6 action probabilities for display
            if policy.head_type == "factorized":
                p_dir = torch.softmax(policy.dir_head(h_lat)[0], dim=-1).cpu().numpy()
                p_j = float(torch.softmax(policy.jump_head(h_lat)[0], dim=-1)[1].item())
                p_c = float(torch.softmax(policy.crouch_head(h_lat)[0], dim=-1)[1].item())
                p_s = float(torch.softmax(policy.spin_head(h_lat)[0], dim=-1)[1].item())
                top_items = [(f"Dir:{dir_names[i]}", float(p_dir[i])) for i in np.argsort(-p_dir)[:3]]
                top_items += [("Btn:Jump", p_j), ("Btn:Spin", p_s), ("Btn:Crouch", p_c)]
                _, _, _, ctrl_t = policy.act(xn, deterministic=True)
                ctrl = ctrl_t.cpu().numpy()
            else:
                probs = torch.softmax(policy.policy_head(h_lat)[0], dim=-1).cpu().numpy()
                top_items = [(f"Act #{i}", float(probs[i])) for i in np.argsort(-probs)[:6]]
                _, _, _, ctrl_t = policy.act(xn, deterministic=True)
                ctrl = ctrl_t.cpu().numpy()

            cur_d = float(np.linalg.norm(env.observations[0, :3] * 50.0 - goal_np))
            best_d = min(best_d, cur_d)
            prog_hist.append(start_d - cur_d)

            if step % stride == 0 or step == 1:
                rgb = env.render(width=384, height=288, channels=3, fov=68.0, distance=5.5, lift=2.4, far=120.0)[0]
                canvas = Image.new("RGB", (680, 288), (15, 23, 42))
                canvas.paste(Image.fromarray(rgb, mode="RGB"), (0, 0))
                draw = ImageDraw.Draw(canvas)
                # Left banner (explicit retail provenance)
                draw.rectangle([(0, 0), (384, 24)], fill=(10, 15, 28))
                draw.text((8, 6), f"SMG1 RETAIL: {level.name} ({variant})  t={step}", fill=(248, 250, 252))
                # Right panel: "What the agent thinks"
                rx = 396
                draw.text((rx, 8), "POLICY THOUGHT DASHBOARD", fill=(56, 189, 248))
                draw.text((rx, 24), f"V(s)={v_val:+.2f}  Dist={cur_d:.1f}m  Best={best_d:.1f}m", fill=(226, 232, 240))
                y_bar = 48
                for lbl, prob in top_items:
                    draw.text((rx, y_bar), f"{lbl:10s} {prob*100:4.1f}%", fill=(203, 213, 225))
                    bw = int(150 * min(max(prob, 0.0), 1.0))
                    draw.rectangle([(rx + 112, y_bar + 2), (rx + 262, y_bar + 12)], fill=(30, 41, 59))
                    draw.rectangle([(rx + 112, y_bar + 2), (rx + 112 + bw, y_bar + 12)], fill=(16, 185, 129))
                    y_bar += 18
                # Mini V(s) sparkline
                draw.text((rx, 166), "V(s) trace:", fill=(148, 163, 184))
                bx0, by0, bx1, by1 = rx, 184, 664, 272
                draw.rectangle([(bx0, by0), (bx1, by1)], fill=(30, 41, 59), outline=(71, 85, 105))
                if len(v_hist) >= 2:
                    vmin, vmax = min(v_hist), max(v_hist)
                    span = max(vmax - vmin, 1e-3)
                    pts = []
                    for k_i, vv in enumerate(v_hist):
                        px = bx0 + 4 + int((bx1 - bx0 - 8) * k_i / max(len(v_hist) - 1, 1))
                        py = by1 - 4 - int((by1 - by0 - 8) * (vv - vmin) / span)
                        pts.append((px, py))
                    draw.line(pts, fill=(56, 189, 248), width=2)
                frames.append(canvas)

            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, _, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            if term[0] or trunc[0]:
                break

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)
        frames[-1].save(snapshot_path)
    return {
        "level": level.name,
        "variant": variant,
        "frames": len(frames),
        "start_dist_m": round(start_d, 3),
        "best_dist_m": round(best_d, 3),
        "net_progress_m": round(start_d - best_d, 3),
        "v_min": round(min(v_hist), 3) if v_hist else 0.0,
        "v_max": round(max(v_hist), 3) if v_hist else 0.0,
        "gif": str(out_gif),
        "snapshot": str(snapshot_path),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "sweet_sweet_original.json")
    p.add_argument("--variant", default="scenario_1")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "rlops_lab_galaxy_20261217.json")
    args = p.parse_args(argv)

    if not args.level.is_file():
        raise FileNotFoundError(f"Genuine retail level missing: {args.level}")

    data = json.loads(args.level.read_text(encoding="utf-8-sig"))
    sel = next(v for v in data["variants"] if v["id"] == args.variant)
    goal_np = np.asarray(
        next(c["position"] for c in data["collectibles"] if c["id"] == sel["goal_star"]),
        dtype=np.float32,
    )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "level": args.level.name,
        "variant": args.variant,
        "retail_local_only": True,
        "budget_controls_per_seed": 256 * 32 * 64 * 2,  # 1,048,576
        "seeds_ablation": list(args.seeds),
        "random_floor": evaluate_random_floor(args.level, args.variant, goal_np, episodes=32),
        "ppo_single_delta_ablation": {},
        "statistical_tests_vs_baseline": {},
        "cross_paradigm_matched_budget": {},
        "thought_dashboard": {},
    }
    print("Random floor:", report["random_floor"], flush=True)

    ablation_specs = [
        ("baseline_ppo_factorized", dict(head_type="factorized", trunc_bootstrap=True, value_clip=True, lr_anneal=True)),
        ("delta_no_trunc_bootstrap", dict(head_type="factorized", trunc_bootstrap=False, value_clip=True, lr_anneal=True)),
        ("delta_no_value_clip", dict(head_type="factorized", trunc_bootstrap=True, value_clip=False, lr_anneal=True)),
        ("delta_no_lr_anneal", dict(head_type="factorized", trunc_bootstrap=True, value_clip=True, lr_anneal=False)),
        ("delta_flat_compact21", dict(head_type="flat", trunc_bootstrap=True, value_clip=True, lr_anneal=True)),
    ]

    best_base_pol = None
    best_base_norm = None
    best_base_prog = -1e9

    with tempfile.TemporaryDirectory(prefix="orbit_rlops_") as tmp:
        tmp_dir = Path(tmp)
        for arm_name, kw in ablation_specs:
            runs = []
            for s in args.seeds:
                row, pol, norm = train_ppo_delta(
                    args.level, args.variant, s, work_dir=tmp_dir, **kw
                )
                runs.append(row)
                prog = row["eval_audit"]["net_progress_m_mean"]
                if arm_name == "baseline_ppo_factorized" and prog > best_base_prog:
                    best_base_prog = prog
                    best_base_pol = pol
                    best_base_norm = norm
                print(
                    f"  [ablation] {arm_name:24s} s={s} | {row['controls_per_sec']:7.0f} ctrl/s | "
                    f"prog={prog:5.2f}m | best={row['eval_audit']['closest_goal_dist_m_best']:5.1f}m | "
                    f"flip={row['eval_audit']['obs_sensitivity_flip_rate']:.2f} | "
                    f"H={row['eval_audit']['action_collapse']['normalized_entropy']:.2f}",
                    flush=True,
                )
            progs = [r["eval_audit"]["net_progress_m_mean"] for r in runs]
            flips = [r["eval_audit"]["obs_sensitivity_flip_rate"] for r in runs]
            ents = [r["eval_audit"]["action_collapse"]["normalized_entropy"] for r in runs]
            report["ppo_single_delta_ablation"][arm_name] = {
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in runs])), 1),
                "net_progress_m_mean": round(float(np.mean(progs)), 3),
                "net_progress_m_iqm": round(interquartile_mean(progs), 3),
                "net_progress_m_ci95": bootstrap_ci(progs, seed=77),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in runs), 3),
                "obs_sensitivity_flip_rate_mean": round(float(np.mean(flips)), 4),
                "norm_entropy_mean": round(float(np.mean(ents)), 4),
                "runs": runs,
            }

        # Formal Mann-Whitney U + Levene + Bonferroni vs baseline_ppo_factorized
        base_progs = [r["eval_audit"]["net_progress_m_mean"] for r in report["ppo_single_delta_ablation"]["baseline_ppo_factorized"]["runs"]]
        n_tests = len(ablation_specs) - 1
        for arm_name, _ in ablation_specs[1:]:
            arm_progs = [r["eval_audit"]["net_progress_m_mean"] for r in report["ppo_single_delta_ablation"][arm_name]["runs"]]
            mw = mann_whitney_u_test(base_progs, arm_progs)
            lev = levene_test(base_progs, arm_progs)
            report["statistical_tests_vs_baseline"][arm_name] = {
                "mann_whitney_u": mw,
                "bonferroni_p": round(min(1.0, mw["p_value"] * n_tests), 6),
                "levene_variance": lev,
            }

        # Cross-paradigm matched-budget (1,048,576 controls/seed, 3 seeds 42..44): OpenAI-ES + BTR
        es_runs = []
        btr_runs = []
        for s in args.seeds[:3]:
            es_row = train_openai_es_gpu(
                args.level, args.variant, s, budget_controls=1048576, work_dir=tmp_dir
            )
            es_runs.append(es_row)
            print(
                f"  [cross-paradigm] openai_es s={s} | {es_row['controls_per_sec']:7.0f} ctrl/s | "
                f"prog={es_row['eval_audit']['net_progress_m_mean']:5.2f}m | best_train={es_row['closest_train_m']:.1f}m",
                flush=True,
            )
            btr_row = fair_btr.train_btr_single_seed(
                args.level, args.variant, s, budget_controls=1048576, eval_episodes=16, work_dir=tmp_dir
            )
            btr_runs.append(btr_row)
            start_d = report["random_floor"]["start_goal_dist_m"]
            b_prog = start_d - btr_row["deterministic_eval"]["closest_goal_m_mean"]
            print(
                f"  [cross-paradigm] btr:compact21 s={s} | {btr_row['controls_per_sec']:7.0f} ctrl/s | "
                f"prog={b_prog:5.2f}m | best_train={btr_row['closest_train_m']:.1f}m",
                flush=True,
            )

        start_d = report["random_floor"]["start_goal_dist_m"]
        report["cross_paradigm_matched_budget"] = {
            "random_floor": report["random_floor"],
            "ppo_factorized_3seeds": {
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in report["ppo_single_delta_ablation"]["baseline_ppo_factorized"]["runs"][:3]])), 1),
                "net_progress_m_mean": round(float(np.mean([r["eval_audit"]["net_progress_m_mean"] for r in report["ppo_single_delta_ablation"]["baseline_ppo_factorized"]["runs"][:3]])), 3),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in report["ppo_single_delta_ablation"]["baseline_ppo_factorized"]["runs"][:3]), 3),
            },
            "ppo_compact21_3seeds": {
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in report["ppo_single_delta_ablation"]["delta_flat_compact21"]["runs"][:3]])), 1),
                "net_progress_m_mean": round(float(np.mean([r["eval_audit"]["net_progress_m_mean"] for r in report["ppo_single_delta_ablation"]["delta_flat_compact21"]["runs"][:3]])), 3),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in report["ppo_single_delta_ablation"]["delta_flat_compact21"]["runs"][:3]), 3),
            },
            "btr_compact21_3seeds": {
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in btr_runs])), 1),
                "net_progress_m_mean": round(float(np.mean([start_d - r["deterministic_eval"]["closest_goal_m_mean"] for r in btr_runs])), 3),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in btr_runs), 3),
                "runs": btr_runs,
            },
            "openai_es_factorized_3seeds": {
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in es_runs])), 1),
                "net_progress_m_mean": round(float(np.mean([r["eval_audit"]["net_progress_m_mean"] for r in es_runs])), 3),
                "best_train_dist_m": round(min(r["closest_train_m"] for r in es_runs), 3),
                "runs": es_runs,
            },
        }

        # Render Thought-by-Thought 3D Dashboard GIF on genuine sweet_sweet_original.json
        if best_base_pol is not None and best_base_norm is not None:
            dash = render_thought_dashboard_gif(
                best_base_pol,
                best_base_norm,
                args.level,
                args.variant,
                goal_np,
                max_steps=int(data.get("max_steps", 2400)),
                out_gif=ROOT / "docs" / "media" / "sweet_sweet_original_dashboard.gif",
                snapshot_path=ROOT / "docs" / "screenshots" / "sweet_sweet_original_dashboard.png",
            )
            report["thought_dashboard"] = dash
            print("Saved thought dashboard:", dash, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved RLOps + Lab Galaxy report to {args.out}")


if __name__ == "__main__":
    main()
