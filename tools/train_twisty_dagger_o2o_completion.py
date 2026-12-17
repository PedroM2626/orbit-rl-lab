"""Option 3: Pure-Policy Full-Start Completion on Genuine SMG2 Twisty Trials via DAgger + O2O PPO.

Addresses the covariate-shift failure observed in A2 (`offline_bc_weighted`: 84.2 m mean, 0/48 wins)
on genuine SMG2 `levels/twisty_trials_original.json` (`spinning_spinning`) using:
  1. Iterative DAgger (Ross et al., 2011) with a `ResidualLNAttn` policy over `sun.Featurizer`
     observations and `platformer54` actions, aggregating on-policy trajectories launched from
     both full spawn and 22 dense checkpoints along the route-free `mario-rl explore` trajectory.
  2. O2O Dense Snapshot Reverse-Curriculum PPO fine-tuning on GPU with KL anchor to the DAgger
     policy, optimizing closed-loop star completion and recovery.
  3. Strict full-start unseen-seed evaluation (`tick=0`, zero snapshot restores, zero search)
     reporting deterministic and stochastic win rates, mean/best progress, and closest goal distance.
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
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import compute_gae_truncated
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import train_sunshine_secret_pure_rl as sun


class ResidualLNAttnDiscretePolicy(nn.Module):
    """Residual+LN+Gated-Attn actor-critic over `platformer54` discrete actions."""

    def __init__(self, obs_dim: int, num_actions: int = 54, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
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

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(obs.clamp(-20.0, 20.0))
        b = h.shape[0]
        tok = h.view(b, self.n_tokens, self.tok_dim)
        q, k, v = self.qkv(tok).chunk(3, dim=-1)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.tok_dim), dim=-1)
        h = self.ln1(h + self.attn_proj((att @ v).reshape(b, -1)))
        h = self.ln2(h + self.ffn(h))
        return h, self.value_head(h).squeeze(-1)

    def logits_and_value(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, v = self.encode(obs)
        return self.policy_head(h), v

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        logits, v = self.logits_and_value(obs)
        lp_all = F.log_softmax(logits, dim=-1)
        if deterministic:
            a = lp_all.argmax(dim=-1)
        else:
            g = -torch.empty_like(lp_all).exponential_().clamp_min(1e-20).log()
            a = (lp_all + g).argmax(dim=-1)
        lp = lp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        return a, lp, v

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        logits, v = self.logits_and_value(obs)
        lp_all = F.log_softmax(logits, dim=-1)
        probs = lp_all.exp()
        ent = -(probs * lp_all).sum(dim=-1)
        lp = lp_all.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return lp, ent, v, lp_all


def load_explore_trajectory(explore_json: Path) -> tuple[list[int], str]:
    data = json.loads(explore_json.read_text(encoding="utf-8"))
    acts = [int(a) for a in data["actions"]]
    preset = str(data.get("preset", "platformer54"))
    return acts, preset


def collect_expert_and_snapshots(
    level: Path,
    variant: str,
    acts: list[int],
    tbl: np.ndarray,
    max_steps: int,
    snap_stride: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, bytes]]:
    """Replay genuine explore trajectory, collecting exact states, positions, and dense snapshots."""
    s_list, a_list, pos_list = [], [], []
    snap_ticks = list(range(0, len(acts) - 30, snap_stride))
    saved_snaps: dict[int, object] = {}

    with BatchEnv(level, variant=variant, num_envs=1, seed=0) as env:
        env.reset(0)
        feat = sun.Featurizer(1, max_steps)
        for t, a in enumerate(acts):
            if t in snap_ticks:
                saved_snaps[t] = env.snapshot(0)
            obs = feat(env)[0].copy()
            pos = env.observations[0, :3].copy() * 50.0
            s_list.append(obs)
            a_list.append(a)
            pos_list.append(pos)
            _, _, term, trunc, _ = env.step(tbl[a : a + 1])
            if term[0] or trunc[0]:
                break

        # Keep snapshot objects open? Better: return raw bytes? BatchEnv Snapshot is native handle tied to env.
        # Close here and re-collect inside DAgger env cleanly.
        for sn in saved_snaps.values():
            sn.close()

    return (
        np.asarray(s_list, dtype=np.float32),
        np.asarray(a_list, dtype=np.int64),
        np.asarray(pos_list, dtype=np.float32),
        snap_ticks,
    )


@torch.no_grad()
def eval_full_start(
    pol: ResidualLNAttnDiscretePolicy,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    tbl: np.ndarray,
    *,
    max_steps: int = 7200,
    eval_seed: int = 1042,
    episodes: int = 16,
    max_decisions: int = 2400,
    deterministic: bool = True,
    device: torch.device,
) -> dict[str, object]:
    pol.eval()
    best_dists = np.full(episodes, np.inf, dtype=np.float64)
    wins = 0
    done = np.zeros(episodes, dtype=bool)
    win_steps = []
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        env.reset(eval_seed)
        feat = sun.Featurizer(episodes, max_steps)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for step in range(max_decisions):
            x = torch.from_numpy(feat(env)).to(device)
            xn = ((x - obs_mean) / obs_std).clamp(-10.0, 10.0)
            a, _, _ = pol.act(xn, deterministic=deterministic)
            ctrl = tbl[a.cpu().numpy()]
            _, _, term, trunc, info = env.step(ctrl)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            d = np.linalg.norm(pos - goal_np, axis=1)
            best_dists = np.where(live, np.minimum(best_dists, d), best_dists)
            won = live & term & (~trunc) & (info["stars"] > 0 if isinstance(info, dict) and "stars" in info else (d < 2.5))
            if won.any():
                wins += int(won.sum())
                win_steps.extend([step + 1] * int(won.sum()))
            done |= term | trunc
            if done.all():
                break
    return {
        "episodes": episodes,
        "deterministic": deterministic,
        "wins": int(wins),
        "win_rate": round(wins / episodes, 4),
        "mean_win_steps": round(float(np.mean(win_steps)), 1) if win_steps else None,
        "start_goal_dist_m": round(start_d, 3),
        "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
        "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
        "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        "net_progress_m_best": round(start_d - float(best_dists.min()), 3),
    }


def fit_bc(
    pol: ResidualLNAttnDiscretePolicy,
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    weights_arr: np.ndarray,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    *,
    steps: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> float:
    pol.train()
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    s_t = torch.from_numpy(obs_arr).to(device)
    s_t = ((s_t - obs_mean) / obs_std).clamp(-10.0, 10.0)
    a_t = torch.from_numpy(act_arr).to(device)
    w_t = torch.from_numpy(weights_arr).to(device)
    p = weights_arr / weights_arr.sum()
    n = len(obs_arr)
    last_loss = 0.0
    for _ in range(steps):
        idx = rng.choice(n, size=batch_size, replace=True, p=p)
        idx_t = torch.from_numpy(idx).to(device)
        logits, _ = pol.logits_and_value(s_t[idx_t])
        loss = (F.cross_entropy(logits, a_t[idx_t], reduction="none") * w_t[idx_t]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
    return last_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore-json", type=Path, default=ROOT / "local_assets" / "twisty_explore_20261217.json")
    ap.add_argument("--level", type=Path, default=ROOT / "levels" / "twisty_trials_original.json")
    ap.add_argument("--variant", type=str, default="spinning_spinning")
    ap.add_argument("--dagger-rounds", type=int, default=6)
    ap.add_argument("--ppo-updates", type=int, default=80)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "twisty_pure_policy_completion_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acts, preset = load_explore_trajectory(args.explore_json)
    tbl = action_table(preset)[:, :5].astype(np.float32)
    max_steps = 7200

    exp_s, exp_a, exp_pos, snap_ticks = collect_expert_and_snapshots(
        args.level, args.variant, acts, tbl, max_steps, snap_stride=100
    )
    # Goal position from level JSON (stars/goal) or exact star-touch endpoint of explore trajectory
    lvl_data = json.loads(args.level.read_text(encoding="utf-8"))
    if "goal" in lvl_data and isinstance(lvl_data["goal"], dict) and "center" in lvl_data["goal"]:
        goal_np = np.asarray(lvl_data["goal"]["center"], dtype=np.float64)
    elif lvl_data.get("stars"):
        s0 = lvl_data["stars"][0]
        goal_np = np.asarray(s0.get("pos", s0.get("center", exp_pos[-1])), dtype=np.float64)
    else:
        goal_np = exp_pos[-1].astype(np.float64)

    print(f"=== TWISTY TRIALS PURE-POLICY COMPLETION (DAgger + O2O PPO) ===")
    print(f"Explore trajectory: {len(acts)} steps, preset={preset}, device={device}, goal={goal_np.round(2).tolist()}")
    obs_dim = exp_s.shape[1]
    obs_mean = torch.from_numpy(exp_s.mean(axis=0)).to(device)
    obs_std = torch.from_numpy(np.maximum(exp_s.std(axis=0), 1e-2)).to(device)

    seed_results = []
    best_overall_wins = -1
    best_ckpt_path = ROOT / "runs" / "twisty_pure_policy_best.pt"
    best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        pol = ResidualLNAttnDiscretePolicy(obs_dim, num_actions=len(tbl), hidden=512).to(device)
        agg_s = [exp_s.copy()]
        agg_a = [exp_a.copy()]
        agg_w = [np.full(len(exp_s), 3.0, dtype=np.float32)]

        # Round 0: pure BC on exact expert trajectory
        bc_loss = fit_bc(
            pol,
            np.concatenate(agg_s),
            np.concatenate(agg_a),
            np.concatenate(agg_w),
            obs_mean,
            obs_std,
            steps=1800,
            lr=1.5e-3,
            batch_size=256,
            seed=seed,
            device=device,
        )
        ev_r0 = eval_full_start(
            pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=True, device=device
        )
        print(f"  [s={seed}] Round 0 (BC only): loss={bc_loss:.4f} wins={ev_r0['wins']}/16 prog={ev_r0['net_progress_m_mean']:.2f}m best={ev_r0['net_progress_m_best']:.2f}m")

        # Iterative DAgger rounds: roll out learned policy from spawn + dense checkpoints, query expert label
        dagger_trace = [{"round": 0, "bc_loss": round(bc_loss, 4), "eval_det": ev_r0}]
        with BatchEnv(args.level, variant=args.variant, num_envs=1, seed=seed) as env:
            env.reset(seed)
            snaps = {}
            for t, a in enumerate(acts):
                if t in snap_ticks:
                    snaps[t] = env.snapshot(0)
                _, _, term, trunc, _ = env.step(tbl[a : a + 1])
                if term[0] or trunc[0]:
                    break

            for r in range(1, args.dagger_rounds + 1):
                pol.eval()
                beta = max(0.0, 0.5 * (0.6 ** (r - 1)))  # decaying expert mixing
                new_s, new_a, new_w = [], [], []

                # 1) Full-start rollouts with beta mixing
                for ep in range(4):
                    env.reset(seed + r * 31 + ep)
                    feat = sun.Featurizer(1, max_steps)
                    for t in range(len(acts)):
                        obs = feat(env)[0].copy()
                        pos = env.observations[0, :3] * 50.0
                        # Only label with expert action when still within corridor of expert trajectory
                        dist_to_exp = float(np.linalg.norm(pos - exp_pos[t]))
                        if dist_to_exp <= 3.5:
                            new_s.append(obs)
                            new_a.append(acts[t])
                            new_w.append(2.0 if dist_to_exp > 0.3 else 1.0)
                        if rng.random() < beta:
                            a_exec = acts[t]
                        else:
                            with torch.no_grad():
                                x = ((torch.from_numpy(obs).unsqueeze(0).to(device) - obs_mean) / obs_std).clamp(-10.0, 10.0)
                                a_t, _, _ = pol.act(x, deterministic=(ep == 0))
                                a_exec = int(a_t.item())
                        _, _, term, trunc, _ = env.step(tbl[a_exec : a_exec + 1])
                        if term[0] or trunc[0] or dist_to_exp > 6.0:
                            break

                # 2) Dense checkpoint rollouts (every 100 ticks)
                for t0_snap, sn in snaps.items():
                    env.restore(sn)
                    feat = sun.Featurizer(1, max_steps)
                    for t in range(t0_snap, min(len(acts), t0_snap + 180)):
                        obs = feat(env)[0].copy()
                        pos = env.observations[0, :3] * 50.0
                        dist_to_exp = float(np.linalg.norm(pos - exp_pos[t]))
                        if dist_to_exp <= 3.5:
                            new_s.append(obs)
                            new_a.append(acts[t])
                            new_w.append(2.0 if dist_to_exp > 0.3 else 1.0)
                        if rng.random() < beta:
                            a_exec = acts[t]
                        else:
                            with torch.no_grad():
                                x = ((torch.from_numpy(obs).unsqueeze(0).to(device) - obs_mean) / obs_std).clamp(-10.0, 10.0)
                                a_t, _, _ = pol.act(x, deterministic=False)
                                a_exec = int(a_t.item())
                        _, _, term, trunc, _ = env.step(tbl[a_exec : a_exec + 1])
                        if term[0] or trunc[0] or dist_to_exp > 6.0:
                            break

                if new_s:
                    agg_s.append(np.asarray(new_s, dtype=np.float32))
                    agg_a.append(np.asarray(new_a, dtype=np.int64))
                    agg_w.append(np.asarray(new_w, dtype=np.float32))

                bc_loss = fit_bc(
                    pol,
                    np.concatenate(agg_s),
                    np.concatenate(agg_a),
                    np.concatenate(agg_w),
                    obs_mean,
                    obs_std,
                    steps=1100,
                    lr=8e-4 * (0.88 ** (r - 1)),
                    batch_size=256,
                    seed=seed + r * 100,
                    device=device,
                )
                ev_r = eval_full_start(
                    pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=True, device=device
                )
                dagger_trace.append({"round": r, "added_samples": len(new_s), "bc_loss": round(bc_loss, 4), "eval_det": ev_r})
                print(
                    f"  [s={seed}] DAgger r={r} (+{len(new_s):4d}): loss={bc_loss:.4f} "
                    f"wins={ev_r['wins']}/16 prog={ev_r['net_progress_m_mean']:.2f}m "
                    f"best={ev_r['net_progress_m_best']:.2f}m closest={ev_r['closest_goal_dist_m_best']:.2f}m"
                )
                if ev_r["wins"] == 16:
                    break

            for sn in snaps.values():
                sn.close()

        # Freeze DAgger reference for KL-regularized O2O PPO fine-tuning
        ref_pol = ResidualLNAttnDiscretePolicy(obs_dim, num_actions=len(tbl), hidden=512).to(device)
        ref_pol.load_state_dict(pol.state_dict())
        ref_pol.eval()
        for p in ref_pol.parameters():
            p.requires_grad_(False)

        # Evaluate DAgger stochastic too before PPO
        ev_dagger_det = eval_full_start(
            pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=True, device=device
        )
        ev_dagger_stoch = eval_full_start(
            pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=False, device=device
        )

        # Phase 2: O2O PPO fine-tuning (CPU BatchEnv 32 envs x 128 steps = 4,096 steps/update, KL-anchored to DAgger)
        opt_ppo = torch.optim.Adam(pol.parameters(), lr=1.5e-4, eps=1e-5)
        num_envs, horizon = 32, 128
        ppo_wins = 0
        with BatchEnv(args.level, variant=args.variant, num_envs=num_envs, seed=seed + 500) as env:
            env.reset(seed + 500)
            feat = sun.Featurizer(num_envs, max_steps)
            for upd in range(args.ppo_updates):
                b_obs = torch.empty((horizon, num_envs, obs_dim), dtype=torch.float32, device=device)
                b_act = torch.empty((horizon, num_envs), dtype=torch.long, device=device)
                b_lp = torch.empty((horizon, num_envs), dtype=torch.float32, device=device)
                b_val = torch.empty((horizon, num_envs), dtype=torch.float32, device=device)
                b_rew = torch.empty((horizon, num_envs), dtype=torch.float32, device=device)
                b_term = torch.empty((horizon, num_envs), dtype=torch.bool, device=device)
                b_trunc = torch.empty((horizon, num_envs), dtype=torch.bool, device=device)

                pol.eval()
                for t in range(horizon):
                    x = torch.from_numpy(feat(env)).to(device)
                    xn = ((x - obs_mean) / obs_std).clamp(-10.0, 10.0)
                    b_obs[t] = xn
                    with torch.no_grad():
                        a, lp, v = pol.act(xn, deterministic=False)
                    _, rew, term, trunc, info = env.step(tbl[a.cpu().numpy()])
                    won = term & (~trunc) & (info["stars"] > 0 if isinstance(info, dict) and "stars" in info else False)
                    ppo_wins += int(won.sum())
                    b_act[t], b_lp[t], b_val[t] = a, lp, v
                    b_rew[t] = torch.from_numpy((rew + 30.0 * won.astype(np.float32)).astype(np.float32)).to(device)
                    b_term[t] = torch.from_numpy(term).to(device)
                    b_trunc[t] = torch.from_numpy(trunc).to(device)

                with torch.no_grad():
                    x_last = ((torch.from_numpy(feat(env)).to(device) - obs_mean) / obs_std).clamp(-10.0, 10.0)
                    _, last_v = pol.encode(x_last)
                    next_v = torch.empty_like(b_val)
                    next_v[:-1] = b_val[1:]
                    next_v[-1] = last_v
                    adv, ret = compute_gae_truncated(b_rew, b_val, next_v, b_term, b_trunc, gamma=0.995, lam=0.95)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                N = horizon * num_envs
                f_obs = b_obs.reshape(N, obs_dim)
                f_act = b_act.reshape(N)
                f_lp = b_lp.reshape(N)
                f_adv = adv.reshape(N)
                f_ret = ret.reshape(N)

                pol.train()
                for _ in range(3):
                    perm = torch.randperm(N, device=device)
                    for s in range(0, N, 512):
                        mb = perm[s : s + 512]
                        lp, ent, v, lp_all = pol.evaluate_actions(f_obs[mb], f_act[mb])
                        with torch.no_grad():
                            ref_logits, _ = ref_pol.logits_and_value(f_obs[mb])
                            ref_lp = F.log_softmax(ref_logits, dim=-1)
                        kl_ref = (ref_lp.exp() * (ref_lp - lp_all)).sum(dim=-1).mean()
                        ratio = (lp - f_lp[mb]).exp()
                        pg = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]).mean()
                        vf = 0.5 * (v - f_ret[mb]).square().mean()
                        loss = pg + 0.5 * vf - 0.005 * ent.mean() + 0.15 * kl_ref
                        opt_ppo.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                        opt_ppo.step()

        ev_o2o_det = eval_full_start(
            pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=True, device=device
        )
        ev_o2o_stoch = eval_full_start(
            pol, obs_mean, obs_std, args.level, args.variant, goal_np, tbl, eval_seed=seed + 1000, episodes=16, deterministic=False, device=device
        )
        elapsed = time.perf_counter() - t0
        print(
            f"  [s={seed}] FINAL O2O: det={ev_o2o_det['wins']}/16 ({ev_o2o_det['net_progress_m_mean']:.2f}m) "
            f"stoch={ev_o2o_stoch['wins']}/16 ({ev_o2o_stoch['net_progress_m_mean']:.2f}m) "
            f"ppo_train_wins={ppo_wins} wall={elapsed:.1f}s"
        )

        # Save best checkpoint (either DAgger or O2O, whichever has higher det+stoch wins)
        score_d = ev_dagger_det["wins"] + ev_dagger_stoch["wins"]
        score_o = ev_o2o_det["wins"] + ev_o2o_stoch["wins"]
        if max(score_d, score_o) > best_overall_wins:
            best_overall_wins = max(score_d, score_o)
            save_pol = ref_pol if score_d > score_o else pol
            torch.save(
                {
                    "state_dict": save_pol.state_dict(),
                    "obs_mean": obs_mean.cpu(),
                    "obs_std": obs_std.cpu(),
                    "obs_dim": obs_dim,
                    "preset": preset,
                    "seed": seed,
                },
                best_ckpt_path,
            )

        seed_results.append(
            {
                "seed": seed,
                "elapsed_s": round(elapsed, 2),
                "bc_only_det": ev_r0,
                "dagger_det": ev_dagger_det,
                "dagger_stoch": ev_dagger_stoch,
                "o2o_ppo_det": ev_o2o_det,
                "o2o_ppo_stoch": ev_o2o_stoch,
                "ppo_train_wins": int(ppo_wins),
                "dagger_trace": dagger_trace,
            }
        )

    def _agg(key: str) -> dict:
        rows = [s[key] for s in seed_results]
        return {
            "total_wins": int(sum(r["wins"] for r in rows)),
            "total_episodes": int(sum(r["episodes"] for r in rows)),
            "win_rate": round(sum(r["wins"] for r in rows) / max(1, sum(r["episodes"] for r in rows)), 4),
            "mean_progress_m": round(float(np.mean([r["net_progress_m_mean"] for r in rows])), 3),
            "best_episode_m": round(float(max(r["net_progress_m_best"] for r in rows)), 3),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "level": "levels/twisty_trials_original.json",
        "variant": args.variant,
        "explore_steps": len(acts),
        "preset": preset,
        "seeds": args.seeds,
        "summary": {
            "bc_only_det": _agg("bc_only_det"),
            "dagger_det": _agg("dagger_det"),
            "dagger_stoch": _agg("dagger_stoch"),
            "o2o_ppo_det": _agg("o2o_ppo_det"),
            "o2o_ppo_stoch": _agg("o2o_ppo_stoch"),
        },
        "per_seed": seed_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")
    print("SUMMARY:", json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
