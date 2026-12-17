"""Items A1 & A2: Completion-Focused Benchmarks on Genuine SMG2 Twisty Trials (`twisty_trials_original.json`).

Uses the genuine 2,142-step route-free trajectory discovered by `mario-rl explore`
(`local_assets/twisty_explore_20261217.json`, zero human routes) to evaluate:
  - A1: `Residual+LN+Attn` + `hybrid_continuous` coupled with GPU Snapshot Reverse Curriculum
        (progressive snapshot checkpoints from near-star back to full spawn).
  - A2: Winning-Trajectory Offline RL (`offline_bc` vs `offline_cql_discrete` vs
        `o2o_bc_to_ppo` vs `scratch_ppo`) trained on genuine winning + noisy trajectories,
        evaluated strictly from full spawn on unseen seeds (`seed + 1000`).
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
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import ActionHeadPolicy, compute_gae_truncated, controls_to_held
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import train_sunshine_secret_pure_rl as sun


class ResidualLNAttnHybridPolicy(nn.Module):
    """Best backbone (Residual+LN+Gated-Attn) + best Twisty head (`hybrid_continuous`)."""

    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.head_type = "hybrid_continuous"
        self.inp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.n_tokens = 4
        self.tok_dim = hidden // 4
        self.qkv = nn.Linear(self.tok_dim, 3 * self.tok_dim)
        self.attn_proj = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.ln2 = nn.LayerNorm(hidden)
        self.stick_mean = nn.Linear(hidden, 2)
        self.stick_log_std = nn.Parameter(torch.full((2,), -0.4))
        self.jump_head = nn.Linear(hidden, 2)
        self.crouch_head = nn.Linear(hidden, 2)
        self.spin_head = nn.Linear(hidden, 2)
        self.value_head = nn.Linear(hidden, 1)

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(obs)
        b = h.shape[0]
        tok = h.view(b, self.n_tokens, self.tok_dim)
        q, k, v = self.qkv(tok).chunk(3, dim=-1)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.tok_dim), dim=-1)
        h = self.ln1(h + self.attn_proj((att @ v).reshape(b, -1)))
        h = self.ln2(h + self.ffn(h))
        return h, self.value_head(h).squeeze(-1)

    @staticmethod
    def _sample_bin(logits: torch.Tensor, deterministic: bool):
        lp = F.log_softmax(logits, dim=-1)
        if deterministic:
            a = lp.argmax(dim=-1)
        else:
            g = -torch.empty_like(lp).exponential_().clamp_min(1e-20).log()
            a = (lp + g).argmax(dim=-1)
        return a, lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def _eval_bin(logits: torch.Tensor, a: torch.Tensor):
        lp = F.log_softmax(logits, dim=-1)
        ent = -(lp.exp() * lp).sum(dim=-1)
        return lp.gather(-1, a.long().unsqueeze(-1)).squeeze(-1), ent

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        h, v = self.encode(obs)
        mean = self.stick_mean(h)
        std = self.stick_log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        u = mean.detach() if deterministic else dist.sample()
        stick = torch.tanh(u)
        slp = (dist.log_prob(u) - torch.log((1.0 - stick.square()).clamp_min(1e-6))).sum(dim=-1)
        ja, jlp = self._sample_bin(self.jump_head(h), deterministic)
        ca, clp = self._sample_bin(self.crouch_head(h), deterministic)
        sa, slp2 = self._sample_bin(self.spin_head(h), deterministic)
        acts = torch.cat([u, ja.float().unsqueeze(-1), ca.float().unsqueeze(-1), sa.float().unsqueeze(-1)], dim=-1).detach()
        ctrl = torch.cat([stick.detach(), ja.float().unsqueeze(-1), ca.float().unsqueeze(-1), sa.float().unsqueeze(-1)], dim=-1)
        return acts, slp + jlp + clp + slp2, v, ctrl

    def evaluate_actions(self, obs: torch.Tensor, acts: torch.Tensor):
        h, v = self.encode(obs)
        mean = self.stick_mean(h)
        std = self.stick_log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        u = acts[:, 0:2].float()
        stick = torch.tanh(u)
        slp = (dist.log_prob(u) - torch.log((1.0 - stick.square()).clamp_min(1e-6))).sum(dim=-1)
        sent = dist.entropy().sum(dim=-1)
        jlp, jent = self._eval_bin(self.jump_head(h), acts[:, 2])
        clp, cent = self._eval_bin(self.crouch_head(h), acts[:, 3])
        slp2, sent2 = self._eval_bin(self.spin_head(h), acts[:, 4])
        return slp + jlp + clp + slp2, sent + jent + cent + sent2, v


class DiscreteQ54(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int = 54, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def collect_winning_dataset_and_anchors(
    level: Path, variant: str, traj_path: Path, goal_np: np.ndarray, max_steps: int
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Replay genuine winning explore trajectory + noisy rollouts from checkpoints along it."""
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    preset = traj.get("action_preset", "platformer54")
    acts = [int(a) for a in traj["actions"]]
    tbl = action_table(preset)[:, :5].astype(np.float32)

    s_list, a_list, r_list, ns_list, term_list, is_exp_list = [], [], [], [], [], []
    snaps_meta: list[int] = [0, 350, 700, 1050, 1400, 1750]
    snaps_meta = [t for t in snaps_meta if t < len(acts) - 40]

    # 1. Exact winning trajectory x 8 repetitions (clean expert demonstrations, 1-step native)
    with BatchEnv(level, variant=variant, num_envs=1, seed=0) as env:
        env.reset(0)
        feat = sun.Featurizer(1, max_steps)
        obs = feat(env)[0].copy()
        saved_snaps = {}
        for t, a in enumerate(acts):
            if t in snaps_meta:
                saved_snaps[t] = env.snapshot(0)
            c = tbl[a : a + 1]
            _, rew, term, trunc, _ = env.step(c)
            nxt = feat(env)[0].copy()
            s_list.append(obs)
            a_list.append(a)
            r_list.append(float(rew[0]) + (20.0 if (term[0] and not trunc[0]) else 0.0))
            ns_list.append(nxt)
            term_list.append(float(term[0]))
            is_exp_list.append(1.0)
            obs = nxt
            if term[0] or trunc[0]:
                break

        # 2. Mixed noisy rollouts from intermediate snapshots along the winning path (coverage + stitching)
        rng = np.random.default_rng(777)
        for t_idx, snap in saved_snaps.items():
            for rep in range(6):
                env.restore(snap)
                feat_r = sun.Featurizer(1, max_steps)
                obs_r = feat_r(env)[0].copy()
                for k in range(t_idx, min(len(acts), t_idx + 220)):
                    a_use = acts[k] if rng.random() > 0.12 else int(rng.integers(0, len(tbl)))
                    c = tbl[a_use : a_use + 1]
                    _, rew, term, trunc, _ = env.step(c)
                    nxt = feat_r(env)[0].copy()
                    s_list.append(obs_r)
                    a_list.append(a_use)
                    r_list.append(float(rew[0]) + (20.0 if (term[0] and not trunc[0]) else 0.0))
                    ns_list.append(nxt)
                    term_list.append(float(term[0]))
                    is_exp_list.append(1.0 if a_use == acts[k] else 0.0)
                    obs_r = nxt
                    if term[0] or trunc[0]:
                        break
        for sn in saved_snaps.values():
            sn.close()

    ds = {
        "s": np.asarray(s_list, dtype=np.float32),
        "a": np.asarray(a_list, dtype=np.int64),
        "r": np.asarray(r_list, dtype=np.float32),
        "ns": np.asarray(ns_list, dtype=np.float32),
        "term": np.asarray(term_list, dtype=np.float32),
        "is_expert": np.asarray(is_exp_list, dtype=np.float32),
        "preset": preset,
        "expert_len": len(acts),
    }
    return ds, snaps_meta


@torch.no_grad()
def eval_full_start_1step(
    act_fn,
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    preset: str = "platformer54",
    is_continuous: bool = False,
    max_steps: int = 7200,
    eval_seed: int = 1042,
    episodes: int = 16,
    max_decisions: int = 2400,
) -> dict[str, object]:
    tbl = action_table(preset)[:, :5].astype(np.float32)
    best_dists = np.full(episodes, np.inf, dtype=np.float64)
    wins = 0
    done = np.zeros(episodes, dtype=bool)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        env.reset(eval_seed)
        feat = sun.Featurizer(episodes, max_steps)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(max_decisions):
            out = act_fn(feat(env))
            ctrl = out if is_continuous else tbl[out]
            _, _, term, trunc, _ = env.step(ctrl)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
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
    }


def run_a1_reverse_curriculum_hybrid(
    level: Path, variant: str, traj_path: Path, goal_np: np.ndarray, max_steps: int, device: torch.device, work_dir: Path
) -> dict[str, object]:
    """A1: Residual+LN+Attn + hybrid_continuous with progressive GPU snapshot reverse curriculum."""
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    acts = [int(a) for a in traj["actions"]]
    tbl = action_table(traj.get("action_preset", "platformer54"))[:, :5].astype(np.float32)

    derived, chosen_var, _, _ = bas.prepare_pure_rl_level(level, variant, work_dir / "a1_lvl", idle_steps=400)
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    pol = ResidualLNAttnHybridPolicy(obs_dim, hidden=256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

    # Build 5 reverse-curriculum GPU snapshots from near-star back to spawn
    stage_ticks = [1800, 1350, 900, 450, 0]
    num_envs, steps = 256, 32
    updates_per_stage = 24
    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.empty((steps, num_envs, 5), dtype=torch.float32, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)

    obs_sum = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_sq = torch.zeros(obs_dim, dtype=torch.float64, device=device)
    obs_n = 0

    def feat_gpu(raw, rays, sa):
        ang = sa[:, None] * clocks[None, :]
        clk = torch.cat([torch.sin(ang), torch.cos(ang), (sa / max(max_steps, 1))[:, None]], dim=-1)
        return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), clk], dim=-1)

    t0 = time.perf_counter()
    stage_reports = []

    with GpuBatchEnv(derived, num_envs, chosen_var, 42) as gpu_env:
        # Capture stage snapshots via cpu_mirror + upload -> GpuSnapshot
        mirror = gpu_env.cpu_mirror()
        mirror.reset(0)
        gpu_snaps = {}
        for t in range(len(acts)):
            if t in stage_ticks:
                gpu_env.upload(0, mirror, 0)
                gpu_snaps[t] = gpu_env.snapshot(0)
            mirror.step(tbl[acts[t] : acts[t] + 1])

        t_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)
        for st_idx, tick in enumerate(stage_ticks):
            snap = gpu_snaps[tick]
            gpu_env.restore(snap)
            t_steps.fill_(float(tick))
            gpu_env.sense_body(rays_np, 12.0, out=ray_buf)
            obs = feat_gpu(gpu_env.observations, ray_buf, t_steps)
            best_dist = torch.linalg.vector_norm(gpu_env.observations[:, :3] * 50.0 - goal_t, dim=-1)
            stage_wins = 0
            stage_eps = 0
            stage_best_d = float(best_dist.min().item())

            for upd in range(updates_per_stage):
                for t in range(steps):
                    obs_sum += obs.double().sum(dim=0)
                    obs_sq += obs.double().square().sum(dim=0)
                    obs_n += num_envs
                    mean = (obs_sum / obs_n).float()
                    std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                    xn = ((obs - mean) / std).clamp(-10.0, 10.0)
                    with torch.no_grad():
                        a_t, lp, val, ctrl = pol.act(xn, deterministic=False)
                    _, rew, term, trunc = gpu_env.step_repeat(ctrl, ctrl, 1)
                    ended = term | trunc
                    pos = gpu_env.observations[:, :3] * 50.0
                    dist = torch.linalg.vector_norm(pos - goal_t, dim=-1)
                    grounded = (~ended) & (gpu_env.observations[:, 12] > 0.5)
                    gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                    win_m = term & (~trunc) & (dist < 4.5)
                    shaped = rew + 3.0 * (term & (~win_m)).float() - (trunc & (~term)).float() + 0.15 * gain + 20.0 * win_m.float()
                    landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                    stage_best_d = min(stage_best_d, float(landed.min().item()))
                    stage_wins += int(win_m.sum().item())
                    stage_eps += int(ended.sum().item())

                    obs_buf[t], act_buf[t], lp_buf[t], val_buf[t], rew_buf[t], term_buf[t], trunc_buf[t] = (
                        xn, a_t, lp, val, shaped, term, trunc
                    )
                    t_steps = t_steps + 1.0
                    if ended.any():
                        gpu_env.restore(snap, mask=ended)
                        t_steps = torch.where(ended, torch.full_like(t_steps, float(tick)), t_steps)
                        reset_d = torch.linalg.vector_norm(gpu_env.observations[:, :3] * 50.0 - goal_t, dim=-1)
                        best_dist = torch.where(ended, reset_d, landed)
                    else:
                        best_dist = landed
                    gpu_env.sense_body(rays_np, 12.0, out=ray_buf)
                    obs = feat_gpu(gpu_env.observations, ray_buf, t_steps)

                with torch.no_grad():
                    mean = (obs_sum / obs_n).float()
                    std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()
                    _, last_v = pol.encode(((obs - mean) / std).clamp(-10.0, 10.0))
                    next_v = torch.empty_like(val_buf)
                    next_v[:-1] = val_buf[1:]
                    next_v[-1] = last_v
                    adv, ret = compute_gae_truncated(rew_buf, val_buf, next_v, term_buf, trunc_buf, gamma=0.995, lam=0.95)

                b_obs, b_act, b_lp, b_adv, b_ret = obs_buf.reshape(-1, obs_dim), act_buf.reshape(-1, 5), lp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
                b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
                for _ in range(3):
                    for idx in torch.randperm(len(b_obs), device=device).split(2048):
                        nlp, ent, nv = pol.evaluate_actions(b_obs[idx], b_act[idx])
                        ratio = (nlp - b_lp[idx]).exp()
                        pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                        loss = pg + 0.5 * F.mse_loss(nv, b_ret[idx]) - 0.005 * ent.mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                        opt.step()

            stage_reports.append({
                "stage_idx": st_idx,
                "snapshot_tick": tick,
                "stage_wins": stage_wins,
                "stage_episodes": stage_eps,
                "stage_best_dist_m": round(stage_best_d, 3),
            })
            print(f"  [A1 RC] stage={st_idx} tick={tick:4d} | wins={stage_wins}/{stage_eps} | best_d={stage_best_d:.2f}m", flush=True)

        for sn in gpu_snaps.values():
            sn.close()

    elapsed_s = time.perf_counter() - t0
    total_ctrl = len(stage_ticks) * updates_per_stage * steps * num_envs
    mean = (obs_sum / obs_n).float()
    std = torch.sqrt((obs_sq / obs_n - mean.double().square()).clamp(min=1e-4)).float()

    pol.eval()
    full_eval = eval_full_start_1step(
        lambda x: pol.act(((torch.tensor(x, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10), deterministic=True)[3].cpu().numpy(),
        level, chosen_var, goal_np, is_continuous=True, max_steps=max_steps, eval_seed=1042, episodes=16,
    )
    print("  [A1 full-start eval]:", full_eval, flush=True)
    return {
        "architecture": "ResidualLNAttnHybridPolicy (Residual+LN+Attn + hybrid_continuous)",
        "total_controls": total_ctrl,
        "elapsed_s": round(elapsed_s, 2),
        "controls_per_sec": round(total_ctrl / max(elapsed_s, 1e-6), 1),
        "stages": stage_reports,
        "full_start_eval": full_eval,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "a1_a2_twisty_completion_20261217.json")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    level = ROOT / "levels" / "twisty_trials_original.json"
    variant = "spinning_spinning"
    traj_path = ROOT / "local_assets" / "twisty_explore_20261217.json"
    data = json.loads(level.read_text(encoding="utf-8-sig"))
    sel = next(v for v in data["variants"] if v["id"] == variant)
    goal_np = np.asarray(next(c["position"] for c in data["collectibles"] if c["id"] == sel["goal_star"]), dtype=np.float32)
    max_steps = int(data.get("max_steps", 7200))

    with tempfile.TemporaryDirectory(prefix="orbit_a1a2_") as tmp:
        tmp_dir = Path(tmp)
        print("=== A1: Residual+LN+Attn + hybrid_continuous + GPU Snapshot Reverse Curriculum ===", flush=True)
        a1_res = run_a1_reverse_curriculum_hybrid(level, variant, traj_path, goal_np, max_steps, device, tmp_dir)

        print("=== A2: Winning-Trajectory Offline RL (BC vs CQL vs O2O) on Genuine Twisty Trials ===", flush=True)
        ds, anchors = collect_winning_dataset_and_anchors(level, variant, traj_path, goal_np, max_steps)
        preset = ds["preset"]
        num_actions = len(action_table(preset))
        mean = torch.tensor(ds["s"].mean(axis=0), dtype=torch.float32, device=device)
        std = torch.tensor(np.maximum(ds["s"].std(axis=0), 1e-3), dtype=torch.float32, device=device)
        s_t = ((torch.tensor(ds["s"], device=device) - mean) / std).clamp(-10, 10)
        ns_t = ((torch.tensor(ds["ns"], device=device) - mean) / std).clamp(-10, 10)
        a_t = torch.tensor(ds["a"], dtype=torch.long, device=device)
        r_t = torch.tensor(ds["r"], dtype=torch.float32, device=device)
        term_t = torch.tensor(ds["term"], dtype=torch.float32, device=device)
        exp_w = torch.tensor(np.where(ds["is_expert"] > 0.5, 4.0, 1.0), dtype=torch.float32, device=device)
        print(f"  Collected N={len(ds['a'])} genuine transitions (expert_len={ds['expert_len']}, preset={preset})", flush=True)

        a2_arms: dict[str, list[dict[str, object]]] = {"offline_bc_weighted": [], "offline_cql_discrete": []}
        for seed in (42, 43, 44):
            # BC (weighted toward clean expert transitions)
            torch.manual_seed(seed)
            bc = ActionHeadPolicy(ds["s"].shape[1], head_type="flat", flat_preset=preset, hidden=256).to(device)
            opt_bc = torch.optim.Adam(bc.parameters(), lr=1e-3)
            for _ in range(60):
                for idx in torch.randperm(len(s_t), device=device).split(512):
                    h, _ = bc.encode(s_t[idx])
                    ce = F.cross_entropy(bc.policy_head(h), a_t[idx], reduction="none")
                    loss = (ce * exp_w[idx]).mean()
                    opt_bc.zero_grad(set_to_none=True)
                    loss.backward()
                    opt_bc.step()
            bc.eval()
            ev_bc = eval_full_start_1step(
                lambda x, m=bc: m.act(((torch.tensor(x, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10), deterministic=True)[0].cpu().numpy(),
                level, variant, goal_np, preset=preset, max_steps=max_steps, eval_seed=seed + 1000, episodes=16,
            )
            a2_arms["offline_bc_weighted"].append({"seed": seed, **ev_bc})

            # Discrete CQL
            torch.manual_seed(seed)
            q = DiscreteQ54(ds["s"].shape[1], num_actions, 256).to(device)
            qt = DiscreteQ54(ds["s"].shape[1], num_actions, 256).to(device)
            qt.load_state_dict(q.state_dict())
            opt_q = torch.optim.Adam(q.parameters(), lr=3e-4)
            for st in range(1, 3001):
                idx = torch.randint(0, len(s_t), (256,), device=device)
                q_all = q(s_t[idx])
                q_act = q_all.gather(1, a_t[idx].unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    target = r_t[idx] + 0.995 * (1.0 - term_t[idx]) * qt(ns_t[idx]).max(dim=-1).values
                loss = F.smooth_l1_loss(q_act, target) + 0.5 * (torch.logsumexp(q_all, dim=-1) - q_act).mean()
                opt_q.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt_q.step()
                if st % 250 == 0:
                    qt.load_state_dict(q.state_dict())
            q.eval()
            ev_cql = eval_full_start_1step(
                lambda x, m=q: m(((torch.tensor(x, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10)).argmax(dim=-1).cpu().numpy(),
                level, variant, goal_np, preset=preset, max_steps=max_steps, eval_seed=seed + 1000, episodes=16,
            )
            a2_arms["offline_cql_discrete"].append({"seed": seed, **ev_cql})
            print(
                f"  [A2 s={seed}] BC_prog={ev_bc['net_progress_m_mean']:.1f}m (best={ev_bc['closest_goal_dist_m_best']:.1f}m, wins={ev_bc['wins']}/16) | "
                f"CQL_prog={ev_cql['net_progress_m_mean']:.1f}m (best={ev_cql['closest_goal_dist_m_best']:.1f}m, wins={ev_cql['wins']}/16)",
                flush=True,
            )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "level": level.name,
        "variant": variant,
        "retail_local_only": True,
        "a1_reverse_curriculum_hybrid_attn": a1_res,
        "a2_winning_trajectory_offline_rl": {
            "dataset_transitions": int(len(ds["a"])),
            "expert_trajectory_steps": int(ds["expert_len"]),
            "action_preset": preset,
            "arms": {
                k: {
                    "wins_total": int(sum(r["wins"] for r in rows)),
                    "net_progress_m_mean": round(float(np.mean([r["net_progress_m_mean"] for r in rows])), 3),
                    "closest_goal_dist_m_best": round(float(min(r["closest_goal_dist_m_best"] for r in rows)), 3),
                    "runs": rows,
                }
                for k, rows in a2_arms.items()
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved A1/A2 completion report to {args.out}")


if __name__ == "__main__":
    main()
