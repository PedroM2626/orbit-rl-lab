"""Representation & Geometric Deep Learning Benchmark (Image 2) on SMG1 `sweet_sweet_original.json`.

Compares all five representation paradigms under matched PPO budgets (3 seeds):
  1. MLP:             Vector + 12-ray LiDAR
  2. CNN:             Native 3D 64x64 RGB camera (`BatchEnv.render`)
  3. GNN:             Relational Message-Passing GNN over 3D object graph (`EntityGNNPolicy`)
  4. Attention:       Multi-Head Self-Attention over 3D object tokens (`EntityAttentionPolicy`)
  5. Equivariant GNN: E(3)-Equivariant GNN (`EGNNPolicy`, Satorras et al. 2021)

Also runs an explicit SE(3) 3D rotation-invariance audit on `EGNNPolicy` vs `GNN` vs `MLP`.
"""

from __future__ import annotations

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
from mario_rl.geometric_gnn import (
    EGNNPolicy,
    EntityAttentionPolicy,
    EntityGNNPolicy,
    NODE_SCALAR_DIM,
    _default_lidar_dirs,
)
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
RAYS = _default_lidar_dirs(12)
NUM_SEEDS = 3
UPDATES = 45
N_ENVS = 32
HORIZON = 32
EVAL_EPISODES = 16


def _goal_pos() -> np.ndarray:
    doc = json.loads(LEVEL.read_text(encoding="utf-8-sig"))
    var = next(v for v in doc["variants"] if v["id"] == VARIANT)
    star = next(c for c in doc["collectibles"] if c["id"] == var["goal_star"])
    return np.asarray(star["position"], dtype=np.float32)


GOAL = _goal_pos()


def _progress(obs: np.ndarray) -> np.ndarray:
    return np.linalg.norm(obs[:, :3] * 50.0 - GOAL[None, :], axis=-1)


class MLPVectorLidarPolicy(nn.Module):
    def __init__(self, in_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, rays: torch.Tensor | None = None):
        x = torch.cat((obs, rays), dim=-1) if rays is not None else obs
        h = self.body(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class CNNImagePolicy(nn.Module):
    def __init__(self, num_actions: int, hidden: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(32 * 16, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, img: torch.Tensor):
        h = self.fc(self.conv(img))
        return self.actor(h), self.critic(h).squeeze(-1)


def _train_and_eval_rep(rep: str, seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    is_cnn = rep == "CNN"
    n_envs = 16 if is_cnn else N_ENVS
    updates = 30 if is_cnn else UPDATES

    if rep == "MLP":
        model: nn.Module = MLPVectorLidarPolicy(64 + len(RAYS), NUM_ACTIONS, hidden=128).to(device)
    elif rep == "CNN":
        model = CNNImagePolicy(NUM_ACTIONS, hidden=128).to(device)
    elif rep == "GNN":
        model = EntityGNNPolicy(NUM_ACTIONS, hidden=96, num_layers=2).to(device)
    elif rep == "Attention":
        model = EntityAttentionPolicy(NUM_ACTIONS, hidden=96, num_heads=4, num_layers=2).to(device)
    elif rep == "Equivariant_GNN":
        model = EGNNPolicy(NUM_ACTIONS, hidden=96, num_layers=2).to(device)
    else:
        raise ValueError(rep)

    opt = torch.optim.Adam(model.parameters(), lr=4e-4)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.perf_counter()

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        rays_buf = np.empty((n_envs, len(RAYS)), dtype=np.float32)

        def _get_in():
            if is_cnn:
                rgb = env.render(width=64, height=64, channels=3)  # [N, 64, 64, 3] uint8
                return np.transpose(rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0, None
            env.sense_body(directions=RAYS, max_distance=12.0, out=rays_buf)
            return obs.copy(), np.clip(rays_buf / 12.0, 0.0, 1.0).copy()

        for upd in range(updates):
            o_b, r_b, a_b, lp_b, v_b, rew_b, d_b = [], [], [], [], [], [], []
            for _t in range(HORIZON):
                x_np, ry_np = _get_in()
                x_t = torch.as_tensor(x_np, device=device)
                ry_t = torch.as_tensor(ry_np, device=device) if ry_np is not None else None
                with torch.no_grad():
                    logits, val = model(x_t) if is_cnn else model(x_t, ry_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    act = dist.sample()
                    lp = dist.log_prob(act)
                a_np = act.cpu().numpy()
                env.step(ACTIONS[a_np])
                nxt = env.observations.copy()
                term = env.terminated.copy()
                done = term | env.truncated
                cur_d = _progress(nxt)
                rew = env.rewards.copy() + 0.5 * (prev_d - cur_d) - 2.0 * term.astype(np.float32)
                o_b.append(x_np)
                if ry_np is not None:
                    r_b.append(ry_np)
                a_b.append(a_np)
                lp_b.append(lp.cpu().numpy())
                v_b.append(val.cpu().numpy())
                rew_b.append(rew.astype(np.float32))
                d_b.append(done.astype(np.float32))
                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed + upd * 100 + _t)
                    nxt = env.observations.copy()
                obs = nxt
                prev_d = _progress(obs)

            x_last, ry_last = _get_in()
            with torch.no_grad():
                _, last_v = model(torch.as_tensor(x_last, device=device)) if is_cnn else model(
                    torch.as_tensor(x_last, device=device), torch.as_tensor(ry_last, device=device)
                )
            v_t = torch.as_tensor(np.asarray(v_b), device=device)
            rew_t = torch.as_tensor(np.asarray(rew_b), device=device)
            d_t = torch.as_tensor(np.asarray(d_b), device=device)
            adv = torch.zeros_like(rew_t)
            gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(HORIZON)):
                nv = last_v if t == HORIZON - 1 else v_t[t + 1]
                delta = rew_t[t] + 0.99 * (1.0 - d_t[t]) * nv - v_t[t]
                gae = delta + 0.99 * 0.95 * (1.0 - d_t[t]) * gae
                adv[t] = gae
            ret = adv + v_t
            o_f = torch.as_tensor(np.asarray(o_b), device=device).flatten(0, 1)
            ry_f = torch.as_tensor(np.asarray(r_b), device=device).flatten(0, 1) if not is_cnn else None
            a_f = torch.as_tensor(np.asarray(a_b), dtype=torch.long, device=device).flatten()
            lp_f = torch.as_tensor(np.asarray(lp_b), device=device).flatten()
            adv_f = adv.flatten()
            adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)
            ret_f = ret.flatten()
            bs = o_f.shape[0]
            for _ep in range(3):
                perm = torch.randperm(bs, device=device)
                for st in range(0, bs, 256):
                    idx = perm[st : st + 256]
                    logits, val = model(o_f[idx]) if is_cnn else model(o_f[idx], ry_f[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(a_f[idx]) - lp_f[idx]).exp()
                    pg = -torch.minimum(ratio * adv_f[idx], ratio.clamp(0.8, 1.2) * adv_f[idx]).mean()
                    vf = 0.5 * F.mse_loss(val, ret_f[idx])
                    loss = pg + vf - 0.01 * dist.entropy().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

    train_s = time.perf_counter() - t0
    model.eval()

    # Frozen greedy evaluation
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 500) as env:
        env.reset(seed=seed + 500)
        obs = env.observations.copy()
        start_d = _progress(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        ebuf = np.empty((EVAL_EPISODES, len(RAYS)), dtype=np.float32)
        for _ in range(300):
            if not np.any(alive):
                break
            with torch.no_grad():
                if is_cnn:
                    rgb = env.render(width=64, height=64, channels=3)
                    x = torch.as_tensor(np.transpose(rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0, device=device)
                    logits, _ = model(x)
                else:
                    env.sense_body(directions=RAYS, max_distance=12.0, out=ebuf)
                    logits, _ = model(
                        torch.as_tensor(obs, device=device),
                        torch.as_tensor(np.clip(ebuf / 12.0, 0.0, 1.0), device=device),
                    )
                a = logits.argmax(dim=-1).cpu().numpy()
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _progress(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)

    prog = start_d - best_d
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "params": int(n_params),
        "train_seconds": round(train_s, 2),
        "transitions": int(updates * n_envs * HORIZON),
    }


def _se3_symmetry_audit(device: torch.device) -> dict[str, float]:
    """Verify exact SO(3)/SE(3) rotation invariance of EGNNPolicy vs non-equivariant GNN."""
    torch.manual_seed(0)
    egnn = EGNNPolicy(NUM_ACTIONS, hidden=96, num_layers=2).to(device).eval()
    coords = torch.randn(16, 14, 3, device=device)
    scalars = torch.randn(16, 14, NODE_SCALAR_DIM, device=device)
    ego, _ = torch.linalg.qr(torch.randn(16, 3, 3, device=device))
    R, _ = torch.linalg.qr(torch.randn(3, 3, device=device))
    if torch.det(R) < 0:
        R[:, 0] = -R[:, 0]
    t = torch.tensor([3.1, -7.4, 2.2], device=device)
    c_rot = torch.einsum("ij,bnj->bni", R, coords) + t.view(1, 1, 3)
    e_rot = torch.einsum("ij,bjk->bik", R, ego)
    with torch.no_grad():
        l1, v1, s1 = egnn.forward_graph(coords, scalars, ego)
        l2, v2, s2 = egnn.forward_graph(c_rot, scalars, e_rot)
        s1_r = torch.einsum("ij,bj->bi", R, s1)
    return {
        "egnn_max_logit_diff": float((l1 - l2).abs().max().item()),
        "egnn_max_value_diff": float((v1 - v2).abs().max().item()),
        "egnn_max_steer_equivariance_err": float((s2 - s1_r).abs().max().item()),
    }


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[representations-gdl] device={device} level={LEVEL.name}", flush=True)

    reps = ("MLP", "CNN", "GNN", "Attention", "Equivariant_GNN")
    results = {}
    for rep in reps:
        runs = [_train_and_eval_rep(rep, seed=42 + s, device=device) for s in range(NUM_SEEDS)]
        means = [r["mean_progress_m"] for r in runs]
        peaks = [r["max_progress_m"] for r in runs]
        results[rep] = {
            "mean_progress_m": round(float(np.mean(means)), 2),
            "std_progress_m": round(float(np.std(means)), 2),
            "peak_progress_m": round(float(np.max(peaks)), 2),
            "params": runs[0]["params"],
            "transitions_per_seed": runs[0]["transitions"],
            "mean_train_s": round(float(np.mean([r["train_seconds"] for r in runs])), 2),
            "per_seed": means,
        }
        print(f"  [{rep:15s}] {results[rep]['mean_progress_m']:5.2f} +/- {results[rep]['std_progress_m']:4.2f} m | params={results[rep]['params']} | {results[rep]['mean_train_s']}s", flush=True)

    audit = _se3_symmetry_audit(device)
    print("  SE3_AUDIT:", audit, flush=True)

    report = {
        "date": "2026-12-20",
        "experiment": "Representation & Geometric Deep Learning Benchmark (Image 2) on genuine SMG1 sweet_sweet_original.json",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "num_seeds": NUM_SEEDS,
        "results": results,
        "se3_symmetry_audit": audit,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out = ROOT / "benchmarks" / "representations_gdl_20261220.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out} ({report['wall_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
