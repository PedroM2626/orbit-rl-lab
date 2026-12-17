"""Controlled Auxiliary Learning Ablation (Pixels vs Vector) on Genuine SMG1 Sweet Sweet.

Tests empirically whether auxiliary representation losses improve closed-loop performance
across two observation modalities under matched GPU budgets and 3 seeds (42, 43, 44):
  1. Native 3D 64x64 RGB Pixels (`ImpalaAuxPolicy`, 262,144 controls/seed on GPU):
     - `impala_pixels_base`:        pure PPO
     - `impala_pixels_drq_aux_spr`: PPO + DrQ random-shift (±4 px) + auxiliary kinematic/reward
                                    prediction ([vel_3d, grounded, rew]) + SPR cosine latent
                                    dynamics with EMA target encoder
  2. Vector State (`ResidualLNAttnAuxPolicy`, 524,288 controls/seed on GPU):
     - `residual_ln_attn_base`:     pure PPO
     - `residual_ln_attn_aux_dyn`:  PPO + auxiliary forward next-state + inverse-dynamics + reward

All rollouts run on genuine imported `levels/sweet_sweet_original.json` with strict
full-start unseen-seed evaluation (`seed + 1000`, 16 episodes x 400 controls).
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

from mario_rl.action_heads import compute_gae_truncated, controls_to_held
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table


def drq_random_shift(img_chw: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style batched random spatial shift on [B, C, H, W] float tensors."""
    b, c, h, w = img_chw.shape
    padded = F.pad(img_chw, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=img_chw.device)[:h]
    arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2).unsqueeze(0).repeat(b, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(b, 1, 1, 2), device=img_chw.device, dtype=torch.float32)
    shift *= 2.0 / (h + 2 * pad)
    grid = base_grid + shift
    return F.grid_sample(padded, grid, padding_mode="zeros", align_corners=False)


class ImpalaAuxPolicy(nn.Module):
    """IMPALA CNN over 64x64 RGB pixels with optional DrQ + Aux kinematic/reward + SPR."""

    def __init__(self, num_actions: int = 21, hidden: int = 256, use_aux: bool = False):
        super().__init__()
        self.use_aux = use_aux
        self.num_actions = num_actions

        def _conv() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 8 * 8, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
            )

        self.conv = _conv()
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        table = action_table("compact21")[:, :5].astype(np.float32)
        self.register_buffer("flat_table", torch.from_numpy(table))

        if use_aux:
            self.target_conv = _conv()
            self.target_conv.load_state_dict(self.conv.state_dict())
            for p in self.target_conv.parameters():
                p.requires_grad_(False)
            self.aux_kin_rew = nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(), nn.Linear(128, 5))
            self.spr_dyn = nn.Sequential(nn.Linear(hidden + 5, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.spr_pred = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    @torch.no_grad()
    def ema_update(self, tau: float = 0.02) -> None:
        if not self.use_aux:
            return
        for p, tp in zip(self.conv.parameters(), self.target_conv.parameters()):
            tp.data.lerp_(p.data, tau)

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
        x = rgb_chw.float() / 255.0
        if self.use_aux:
            x = drq_random_shift(x, pad=4)
        h = self.conv(x)
        v = self.value_head(h).squeeze(-1)
        lp_all = F.log_softmax(self.policy_head(h), dim=-1)
        probs = lp_all.exp()
        ent = -(probs * lp_all).sum(dim=-1)
        lp = lp_all.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent, v, h


class ResidualLNAttnAuxPolicy(nn.Module):
    """Residual+LN+Gated-Attn vector policy with optional forward/inverse/reward auxiliary heads."""

    def __init__(self, obs_dim: int, num_actions: int = 21, hidden: int = 256, use_aux: bool = False):
        super().__init__()
        self.use_aux = use_aux
        self.obs_dim = obs_dim
        self.inp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.n_tokens = 4
        self.tok_dim = hidden // 4
        self.qkv = nn.Linear(self.tok_dim, 3 * self.tok_dim)
        self.attn_proj = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.ln2 = nn.LayerNorm(hidden)
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        table = action_table("compact21")[:, :5].astype(np.float32)
        self.register_buffer("flat_table", torch.from_numpy(table))

        if use_aux:
            self.fwd_head = nn.Sequential(nn.Linear(hidden + 5, hidden), nn.SiLU(), nn.Linear(hidden, obs_dim))
            self.inv_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, num_actions))
            self.rew_head = nn.Sequential(nn.Linear(hidden + 5, 128), nn.SiLU(), nn.Linear(128, 1))

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(obs.clamp(-20.0, 20.0))
        b = h.shape[0]
        tok = h.view(b, self.n_tokens, self.tok_dim)
        q, k, v = self.qkv(tok).chunk(3, dim=-1)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.tok_dim), dim=-1)
        h = self.ln1(h + self.attn_proj((att @ v).reshape(b, -1)))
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
        return lp, ent, v, h


@torch.no_grad()
def _eval_gpu(level: Path, pol: nn.Module, *, pixels: bool, seed: int, device: torch.device) -> dict:
    pol.eval()
    num_envs = 16
    with GpuBatchEnv(level, num_envs, "", seed) as env:
        env.reset(seed)
        start_pos = env.observations[:, :3].clone() * 50.0
        best_d = torch.zeros(num_envs, device=device)
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        wins = 0
        frame_gpu = torch.empty((num_envs, 64, 64, 3), dtype=torch.uint8, device=device) if pixels else None
        for step in range(400):
            if pixels:
                env.render(width=64, height=64, channels=3, out=frame_gpu)
                inp = frame_gpu.permute(0, 3, 1, 2).contiguous()
            else:
                inp = env.observations
            _, _, _, first = pol.act(inp, deterministic=True)
            held = controls_to_held(first)
            _, _, term, trunc, success, reached = env.step_autoreset(first, held, 2, seed=seed + step + 1)
            d = torch.linalg.vector_norm(reached[:, :3] * 50.0 - start_pos, dim=-1)
            best_d = torch.where(alive, torch.maximum(best_d, d), best_d)
            wins += int((alive & term & (~trunc) & success).sum().item())
            alive &= ~(term | trunc)
            if not alive.any():
                break
    return {
        "mean_progress_m": round(float(best_d.mean().item()), 3),
        "std_progress_m": round(float(best_d.std().item()), 3),
        "max_progress_m": round(float(best_d.max().item()), 3),
        "star_wins": int(wins),
    }


def run_pixel_arm(level: Path, *, use_aux: bool, seed: int, updates: int, device: torch.device) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_envs, steps = 64, 32
    pol = ImpalaAuxPolicy(use_aux=use_aux).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

    b_rgb = torch.empty((steps, num_envs, 3, 64, 64), dtype=torch.uint8, device=device)
    b_nrgb = torch.empty((steps, num_envs, 3, 64, 64), dtype=torch.uint8, device=device)
    b_kin = torch.empty((steps, num_envs, 5), dtype=torch.float32, device=device)
    b_act = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    b_lp = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_val = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_term = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    b_trunc = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    frame_gpu = torch.empty((num_envs, 64, 64, 3), dtype=torch.uint8, device=device)
    aux_loss_hist = []

    with GpuBatchEnv(level, num_envs, "", seed) as env:
        env.reset(seed)
        env.render(width=64, height=64, channels=3, out=frame_gpu)
        chw = frame_gpu.permute(0, 3, 1, 2).contiguous()

        for upd in range(updates):
            for t in range(steps):
                obs_before = env.observations.clone()
                b_rgb[t] = chw
                with torch.no_grad():
                    a, lp, v, first = pol.act(chw, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, _, _ = env.step_autoreset(first, held, 2, seed=seed + upd * steps + t + 1)
                env.render(width=64, height=64, channels=3, out=frame_gpu)
                nxt_chw = frame_gpu.permute(0, 3, 1, 2).contiguous()
                b_nrgb[t] = nxt_chw
                kin = torch.cat([obs_before[:, 3:6], (obs_before[:, 12:13] > 0.5).float(), rew.unsqueeze(-1)], dim=-1)
                b_kin[t] = kin
                b_act[t], b_lp[t], b_val[t], b_rew[t], b_term[t], b_trunc[t] = a, lp, v, rew, term, trunc
                chw = nxt_chw

            with torch.no_grad():
                _, last_v = pol.encode(chw)
                next_v = torch.empty_like(b_val)
                next_v[:-1] = b_val[1:]
                next_v[-1] = last_v
                adv, ret = compute_gae_truncated(b_rew, b_val, next_v, b_term, b_trunc, gamma=0.99, lam=0.95)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            N = steps * num_envs
            f_rgb = b_rgb.reshape(N, 3, 64, 64)
            f_nrgb = b_nrgb.reshape(N, 3, 64, 64)
            f_kin = b_kin.reshape(N, 5)
            f_act = b_act.reshape(N)
            f_lp = b_lp.reshape(N)
            f_adv = adv.reshape(N)
            f_ret = ret.reshape(N)
            f_alive = (~(b_term | b_trunc)).reshape(N).float()

            for _ in range(3):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, 256):
                    mb = perm[s : s + 256]
                    lp, ent, v, h = pol.evaluate_actions(f_rgb[mb], f_act[mb])
                    ratio = (lp - f_lp[mb]).exp()
                    pg = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]).mean()
                    vf = 0.5 * (v - f_ret[mb]).square().mean()
                    loss = pg + 0.5 * vf - 0.01 * ent.mean()
                    if use_aux:
                        kin_loss = F.mse_loss(pol.aux_kin_rew(h), f_kin[mb])
                        a_vec = pol.flat_table.index_select(0, f_act[mb])
                        z_pred = F.normalize(pol.spr_pred(pol.spr_dyn(torch.cat([h, a_vec], dim=-1))), dim=-1)
                        with torch.no_grad():
                            nx = drq_random_shift(f_nrgb[mb].float() / 255.0, pad=4)
                            z_tgt = F.normalize(pol.target_conv(nx), dim=-1)
                        spr_loss = ((1.0 - (z_pred * z_tgt).sum(dim=-1)) * f_alive[mb]).mean()
                        aux_tot = 0.25 * kin_loss + 0.25 * spr_loss
                        loss = loss + aux_tot
                        aux_loss_hist.append(float(aux_tot.item()))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()
                    if use_aux:
                        pol.ema_update(tau=0.02)

    train_s = time.perf_counter() - t0
    ev = _eval_gpu(level, pol, pixels=True, seed=seed + 1000, device=device)
    ev["train_wall_s"] = round(train_s, 2)
    ev["controls"] = int(updates * num_envs * steps * 2)
    ev["final_aux_loss"] = round(float(np.mean(aux_loss_hist[-32:])), 5) if aux_loss_hist else 0.0
    return ev


def run_vector_arm(level: Path, *, use_aux: bool, seed: int, updates: int, device: torch.device) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_envs, steps = 128, 32

    with GpuBatchEnv(level, num_envs, "", seed) as env:
        env.reset(seed)
        obs_dim = env.observations.shape[-1]
        pol = ResidualLNAttnAuxPolicy(obs_dim, use_aux=use_aux).to(device)
        opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

        b_obs = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
        b_nobs = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
        b_act = torch.empty((steps, num_envs), dtype=torch.long, device=device)
        b_lp = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        b_val = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        b_rew = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        b_term = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
        b_trunc = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
        aux_loss_hist = []

        for upd in range(updates):
            for t in range(steps):
                obs_cur = env.observations.clone()
                b_obs[t] = obs_cur
                with torch.no_grad():
                    a, lp, v, first = pol.act(obs_cur, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, _, reached = env.step_autoreset(first, held, 2, seed=seed + upd * steps + t + 1)
                b_nobs[t] = reached
                b_act[t], b_lp[t], b_val[t], b_rew[t], b_term[t], b_trunc[t] = a, lp, v, rew, term, trunc

            with torch.no_grad():
                _, last_v = pol.encode(env.observations)
                next_v = torch.empty_like(b_val)
                next_v[:-1] = b_val[1:]
                next_v[-1] = last_v
                adv, ret = compute_gae_truncated(b_rew, b_val, next_v, b_term, b_trunc, gamma=0.99, lam=0.95)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            N = steps * num_envs
            f_obs = b_obs.reshape(N, obs_dim)
            f_nobs = b_nobs.reshape(N, obs_dim)
            f_act = b_act.reshape(N)
            f_lp = b_lp.reshape(N)
            f_adv = adv.reshape(N)
            f_ret = ret.reshape(N)
            f_rew = b_rew.reshape(N)
            f_alive = (~(b_term | b_trunc)).reshape(N).float()

            for _ in range(4):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, 512):
                    mb = perm[s : s + 512]
                    lp, ent, v, h = pol.evaluate_actions(f_obs[mb], f_act[mb])
                    ratio = (lp - f_lp[mb]).exp()
                    pg = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]).mean()
                    vf = 0.5 * (v - f_ret[mb]).square().mean()
                    loss = pg + 0.5 * vf - 0.01 * ent.mean()
                    if use_aux:
                        a_vec = pol.flat_table.index_select(0, f_act[mb])
                        h_next, _ = pol.encode(f_nobs[mb])
                        fwd_pred = pol.fwd_head(torch.cat([h, a_vec], dim=-1))
                        fwd_loss = ((fwd_pred - f_nobs[mb].clamp(-20.0, 20.0)).square().mean(-1) * f_alive[mb]).mean()
                        inv_logits = pol.inv_head(torch.cat([h, h_next], dim=-1))
                        inv_loss = (F.cross_entropy(inv_logits, f_act[mb], reduction="none") * f_alive[mb]).mean()
                        rew_loss = F.mse_loss(pol.rew_head(torch.cat([h, a_vec], dim=-1)).squeeze(-1), f_rew[mb])
                        aux_tot = 0.1 * fwd_loss + 0.1 * inv_loss + 0.1 * rew_loss
                        loss = loss + aux_tot
                        aux_loss_hist.append(float(aux_tot.item()))
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()

    train_s = time.perf_counter() - t0
    ev = _eval_gpu(level, pol, pixels=False, seed=seed + 1000, device=device)
    ev["train_wall_s"] = round(train_s, 2)
    ev["controls"] = int(updates * num_envs * steps * 2)
    ev["final_aux_loss"] = round(float(np.mean(aux_loss_hist[-32:])), 5) if aux_loss_hist else 0.0
    return ev


def _agg(rows: list[dict]) -> dict:
    p = [r["mean_progress_m"] for r in rows]
    return {
        "mean_progress_m": round(float(np.mean(p)), 3),
        "std_progress_m": round(float(np.std(p)), 3),
        "best_episode_m": round(float(max(r["max_progress_m"] for r in rows)), 3),
        "total_star_wins": int(sum(r["star_wins"] for r in rows)),
        "mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in rows])), 2),
        "seeds": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--pixel-updates", type=int, default=64)
    ap.add_argument("--vector-updates", type=int, default=64)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "auxiliary_learning_ablation_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    level = ROOT / "levels" / "sweet_sweet_original.json"

    res: dict[str, list[dict]] = {
        "impala_pixels_base": [],
        "impala_pixels_drq_aux_spr": [],
        "residual_ln_attn_base": [],
        "residual_ln_attn_aux_dyn": [],
    }
    print("=== AUXILIARY LEARNING ABLATION (sweet_sweet_original.json) ===")
    for seed in args.seeds:
        for name, fn in [
            ("impala_pixels_base", lambda: run_pixel_arm(level, use_aux=False, seed=seed, updates=args.pixel_updates, device=device)),
            ("impala_pixels_drq_aux_spr", lambda: run_pixel_arm(level, use_aux=True, seed=seed, updates=args.pixel_updates, device=device)),
            ("residual_ln_attn_base", lambda: run_vector_arm(level, use_aux=False, seed=seed, updates=args.vector_updates, device=device)),
            ("residual_ln_attn_aux_dyn", lambda: run_vector_arm(level, use_aux=True, seed=seed, updates=args.vector_updates, device=device)),
        ]:
            r = fn()
            res[name].append(r)
            print(f"  [s={seed}] {name:26s}: mean={r['mean_progress_m']:6.2f}m max={r['max_progress_m']:6.2f}m wall={r['train_wall_s']:.1f}s")

    summary = {k: _agg(v) for k, v in res.items()}
    pix_delta = summary["impala_pixels_drq_aux_spr"]["mean_progress_m"] - summary["impala_pixels_base"]["mean_progress_m"]
    vec_delta = summary["residual_ln_attn_aux_dyn"]["mean_progress_m"] - summary["residual_ln_attn_base"]["mean_progress_m"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "level": "levels/sweet_sweet_original.json",
        "seeds": args.seeds,
        "arms": summary,
        "deltas_m": {
            "pixels_drq_aux_spr_minus_base_m": round(pix_delta, 3),
            "vector_aux_dyn_minus_base_m": round(vec_delta, 3),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")
    print(f"DELTAS: pixels={pix_delta:+.2f}m, vector={vec_delta:+.2f}m")


if __name__ == "__main__":
    main()
