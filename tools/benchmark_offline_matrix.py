"""Offline RL & Perturbation Benchmark Matrix on genuine SMG1 `sweet_sweet_original.json`.

Implements the complete 5-dataset benchmark matrix:
  1. Random:      BC, CQL, IQL, BCQ
  2. Suboptimal:  BC, CQL, IQL, BCQ
  3. Expert:      BC, CQL, IQL, BCQ
  4. Mixed:       BC, CQL, IQL, BCQ
  5. Perturbed:   DAgger, IQL, O2O (IQL -> PPO online fine-tuning)

All transitions are collected strictly from genuine simulator rollouts on
`levels/sweet_sweet_original.json` (no synthetic datasets).
"""

from __future__ import annotations

import json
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
from mario_rl.offline_bql import BCLearner, DiscreteBCQLearner, DiscreteCQLLearner, IQLLearner
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
NUM_SEEDS = 3
DATASET_SIZE = 16384
TRAIN_STEPS = 400
BATCH_SIZE = 256
EVAL_EPISODES = 16
EVAL_MAX_STEPS = 300


def _goal_pos() -> np.ndarray:
    doc = json.loads(LEVEL.read_text(encoding="utf-8-sig"))
    var = next(v for v in doc["variants"] if v["id"] == VARIANT)
    star = next(c for c in doc["collectibles"] if c["id"] == var["goal_star"])
    return np.asarray(star["position"], dtype=np.float32)


GOAL = _goal_pos()


def _progress(obs: np.ndarray) -> np.ndarray:
    pos = obs[:, :3] * 50.0
    return np.linalg.norm(pos - GOAL[None, :], axis=-1)


def _shaped_reward(prev_d: np.ndarray, cur_d: np.ndarray, term: np.ndarray, base_r: np.ndarray) -> np.ndarray:
    return base_r + 0.5 * (prev_d - cur_d) - 2.0 * term.astype(np.float32)


def _train_quick_ppo_policy(num_updates: int, seed: int, device: torch.device) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = nn.Sequential(
        nn.Linear(64, 128), nn.LayerNorm(128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
    ).to(device)
    pi_head = nn.Linear(128, NUM_ACTIONS).to(device)
    v_head = nn.Linear(128, 1).to(device)
    opt = torch.optim.Adam(list(net.parameters()) + list(pi_head.parameters()) + list(v_head.parameters()), lr=5e-4)

    n_envs, horizon = 32, 32
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        for _ in range(num_updates):
            o_buf, a_buf, lp_buf, v_buf, r_buf, d_buf = [], [], [], [], [], []
            for _t in range(horizon):
                x = torch.as_tensor(obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    h = net(x)
                    logits = pi_head(h)
                    val = v_head(h).squeeze(-1)
                    dist = torch.distributions.Categorical(logits=logits)
                    act = dist.sample()
                    lp = dist.log_prob(act)
                a_np = act.cpu().numpy()
                env.step(ACTIONS[a_np])
                nxt = env.observations.copy()
                term = env.terminated.copy()
                trunc = env.truncated.copy()
                done = term | trunc
                cur_d = _progress(nxt)
                rew = _shaped_reward(prev_d, cur_d, term, env.rewards.copy())
                o_buf.append(obs)
                a_buf.append(a_np)
                lp_buf.append(lp.cpu().numpy())
                v_buf.append(val.cpu().numpy())
                r_buf.append(rew)
                d_buf.append(done.astype(np.float32))
                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed + _t)
                    nxt = env.observations.copy()
                obs = nxt
                prev_d = _progress(obs)

            o_t = torch.as_tensor(np.asarray(o_buf), dtype=torch.float32, device=device)
            a_t = torch.as_tensor(np.asarray(a_buf), dtype=torch.long, device=device)
            lp_t = torch.as_tensor(np.asarray(lp_buf), dtype=torch.float32, device=device)
            v_t = torch.as_tensor(np.asarray(v_buf), dtype=torch.float32, device=device)
            r_t = torch.as_tensor(np.asarray(r_buf), dtype=torch.float32, device=device)
            d_t = torch.as_tensor(np.asarray(d_buf), dtype=torch.float32, device=device)
            with torch.no_grad():
                last_v = v_head(net(torch.as_tensor(obs, dtype=torch.float32, device=device))).squeeze(-1)
            adv = torch.zeros_like(r_t)
            gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(horizon)):
                nv = last_v if t == horizon - 1 else v_t[t + 1]
                delta = r_t[t] + 0.99 * (1.0 - d_t[t]) * nv - v_t[t]
                gae = delta + 0.99 * 0.95 * (1.0 - d_t[t]) * gae
                adv[t] = gae
            ret = adv + v_t
            o_f, a_f, lp_f, adv_f, ret_f = o_t.flatten(0, 1), a_t.flatten(), lp_t.flatten(), adv.flatten(), ret.flatten()
            adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)
            for _ep in range(3):
                h = net(o_f)
                logits = pi_head(h)
                val = v_head(h).squeeze(-1)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(a_f) - lp_f).exp()
                pg = -torch.minimum(ratio * adv_f, ratio.clamp(0.8, 1.2) * adv_f).mean()
                vf = 0.5 * F.mse_loss(val, ret_f)
                ent = dist.entropy().mean()
                loss = pg + vf - 0.01 * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + list(pi_head.parameters()) + list(v_head.parameters()), 0.5)
                opt.step()

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.pi = pi_head
            self.v = v_head

        def forward(self, x):
            h = self.net(x)
            return self.pi(h), self.v(h).squeeze(-1)

    return _Wrap().eval()


def _collect_dataset(policy_fn, n_trans: int, seed: int, obs_noise: float = 0.0, act_slip: float = 0.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_envs = 32
    obs_l, act_l, rew_l, nxt_l, done_l = [], [], [], [], []
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        steps_needed = (n_trans + n_envs - 1) // n_envs
        for s in range(steps_needed):
            noisy_obs = obs + (rng.normal(0.0, obs_noise, size=obs.shape).astype(np.float32) if obs_noise > 0 else 0.0)
            acts = policy_fn(noisy_obs, rng)
            if act_slip > 0:
                slip = rng.random(n_envs) < act_slip
                acts = np.where(slip, rng.integers(0, NUM_ACTIONS, size=n_envs), acts)
            env.step(ACTIONS[acts])
            nxt = env.observations.copy()
            term = env.terminated.copy()
            trunc = env.truncated.copy()
            done = term | trunc
            cur_d = _progress(nxt)
            rew = _shaped_reward(prev_d, cur_d, term, env.rewards.copy())
            obs_l.append(noisy_obs)
            act_l.append(acts.astype(np.int64))
            rew_l.append(rew.astype(np.float32))
            nxt_l.append(nxt + (rng.normal(0.0, obs_noise, size=nxt.shape).astype(np.float32) if obs_noise > 0 else 0.0))
            done_l.append(done.astype(np.float32))
            if np.any(done):
                env.reset_done(done.astype(np.uint8), seed=seed + s + 1)
                nxt = env.observations.copy()
            obs = nxt
            prev_d = _progress(obs)

    return {
        "obs": np.concatenate(obs_l, axis=0)[:n_trans],
        "actions": np.concatenate(act_l, axis=0)[:n_trans],
        "rewards": np.concatenate(rew_l, axis=0)[:n_trans],
        "next_obs": np.concatenate(nxt_l, axis=0)[:n_trans],
        "done": np.concatenate(done_l, axis=0)[:n_trans],
    }


def _collect_expert_route_dataset(n_trans: int, seed: int) -> dict[str, np.ndarray]:
    """Collect real expert transitions by replaying the verified Sweet Sweet sequence with nearest compact21 action."""
    seq_doc = json.loads((ROOT / "examples" / "sequences" / "sweet_sweet_scenario_1.json").read_text(encoding="utf-8-sig"))
    raw_ctrl = np.asarray(seq_doc["controls"], dtype=np.float32)
    # Map each 5D control to closest compact21 action
    diffs = np.linalg.norm(raw_ctrl[:, None, :5] - ACTIONS[None, :, :5], axis=-1)
    expert_acts = diffs.argmin(axis=-1)

    obs_l, act_l, rew_l, nxt_l, done_l = [], [], [], [], []
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=1, seed=seed) as env:
        while len(obs_l) < n_trans:
            env.reset(seed=seed + len(obs_l))
            obs = env.observations.copy()
            prev_d = _progress(obs)
            for k in range(len(raw_ctrl)):
                env.step(raw_ctrl[k : k + 1, :5])
                nxt = env.observations.copy()
                term = env.terminated.copy()
                trunc = env.truncated.copy()
                done = term | trunc
                cur_d = _progress(nxt)
                rew = _shaped_reward(prev_d, cur_d, term, env.rewards.copy())
                obs_l.append(obs[0])
                act_l.append(int(expert_acts[k]))
                rew_l.append(float(rew[0]))
                nxt_l.append(nxt[0])
                done_l.append(float(done[0]))
                obs = nxt
                prev_d = cur_d
                if done[0] or len(obs_l) >= n_trans:
                    break
    return {
        "obs": np.asarray(obs_l[:n_trans], dtype=np.float32),
        "actions": np.asarray(act_l[:n_trans], dtype=np.int64),
        "rewards": np.asarray(rew_l[:n_trans], dtype=np.float32),
        "next_obs": np.asarray(nxt_l[:n_trans], dtype=np.float32),
        "done": np.asarray(done_l[:n_trans], dtype=np.float32),
    }


def _eval_policy(act_fn, seed: int, obs_noise: float = 0.0, act_slip: float = 0.0) -> dict[str, float]:
    rng = np.random.default_rng(seed + 1000)
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        start_d = _progress(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        wins = np.zeros(EVAL_EPISODES, dtype=bool)
        for _ in range(EVAL_MAX_STEPS):
            if not np.any(alive):
                break
            o_in = obs + (rng.normal(0.0, obs_noise, size=obs.shape).astype(np.float32) if obs_noise > 0 else 0.0)
            a = act_fn(o_in)
            if act_slip > 0:
                slip = rng.random(EVAL_EPISODES) < act_slip
                a = np.where(slip, rng.integers(0, NUM_ACTIONS, size=EVAL_EPISODES), a)
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _progress(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            wins |= alive & (env.rewards > 20.0)
            alive &= ~(env.terminated | env.truncated)
    prog = start_d - best_d
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "win_rate": round(float(np.mean(wins)), 3),
    }


def _train_offline(algo: str, ds: dict[str, np.ndarray], seed: int, device: torch.device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_t = torch.as_tensor(ds["obs"], device=device)
    act_t = torch.as_tensor(ds["actions"], device=device)
    rew_t = torch.as_tensor(ds["rewards"], device=device)
    nxt_t = torch.as_tensor(ds["next_obs"], device=device)
    done_t = torch.as_tensor(ds["done"], device=device)
    n = obs_t.shape[0]

    if algo == "BC":
        learner = BCLearner(64, NUM_ACTIONS, hidden=192, device=device)
    elif algo == "CQL":
        learner = DiscreteCQLLearner(64, NUM_ACTIONS, hidden=192, alpha=0.5, device=device)
    elif algo == "IQL":
        learner = IQLLearner(64, NUM_ACTIONS, hidden=192, expectile=0.7, beta=3.0, device=device)
    elif algo == "BCQ":
        learner = DiscreteBCQLearner(64, NUM_ACTIONS, hidden=192, threshold=0.3, device=device)
    else:
        raise ValueError(algo)

    for _ in range(TRAIN_STEPS):
        idx = torch.randint(0, n, (BATCH_SIZE,), device=device)
        if algo == "BC":
            learner.update(obs_t[idx], act_t[idx])
        else:
            learner.update(obs_t[idx], act_t[idx], rew_t[idx], nxt_t[idx], done_t[idx])
    return learner


def _run_dagger(expert_policy: nn.Module, init_ds: dict[str, np.ndarray], seed: int, device: torch.device, obs_noise: float, act_slip: float) -> BCLearner:
    learner = _train_offline("BC", init_ds, seed, device)
    agg_obs = [init_ds["obs"]]
    agg_act = [init_ds["actions"]]
    rng = np.random.default_rng(seed + 55)
    for r in range(3):
        with BatchEnv(LEVEL, variant=VARIANT, num_envs=16, seed=seed + r * 10) as env:
            env.reset(seed=seed + r * 10)
            obs = env.observations.copy()
            r_o, r_a = [], []
            for _ in range(128):
                o_in = obs + rng.normal(0.0, obs_noise, size=obs.shape).astype(np.float32)
                a_stu = learner.act(o_in, greedy=True)
                with torch.no_grad():
                    a_exp = expert_policy(torch.as_tensor(obs, dtype=torch.float32, device=device))[0].argmax(-1).cpu().numpy()
                r_o.append(o_in)
                r_a.append(a_exp)
                slip = rng.random(16) < act_slip
                a_exec = np.where(slip, rng.integers(0, NUM_ACTIONS, size=16), a_stu)
                env.step(ACTIONS[a_exec])
                done = env.terminated | env.truncated
                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed + r * 100 + _)
                obs = env.observations.copy()
        agg_obs.append(np.concatenate(r_o, axis=0))
        agg_act.append(np.concatenate(r_a, axis=0))
        obs_t = torch.as_tensor(np.concatenate(agg_obs, axis=0), device=device)
        act_t = torch.as_tensor(np.concatenate(agg_act, axis=0), device=device)
        for _ in range(150):
            idx = torch.randint(0, obs_t.shape[0], (BATCH_SIZE,), device=device)
            learner.update(obs_t[idx], act_t[idx])
    return learner


def _run_o2o_iql(init_ds: dict[str, np.ndarray], seed: int, device: torch.device, obs_noise: float, act_slip: float) -> IQLLearner:
    """Offline-to-Online IQL: pretrain offline with IQL, then fine-tune online on perturbed rollouts."""
    learner = _train_offline("IQL", init_ds, seed, device)
    obs_buf = list(init_ds["obs"])
    act_buf = list(init_ds["actions"])
    rew_buf = list(init_ds["rewards"])
    nxt_buf = list(init_ds["next_obs"])
    done_buf = list(init_ds["done"])
    rng = np.random.default_rng(seed + 99)

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=16, seed=seed + 77) as env:
        env.reset(seed=seed + 77)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        for rd in range(4):
            for _ in range(96):
                o_in = obs + rng.normal(0.0, obs_noise, size=obs.shape).astype(np.float32)
                a = learner.act(o_in, greedy=False)
                slip = rng.random(16) < act_slip
                a_exec = np.where(slip, rng.integers(0, NUM_ACTIONS, size=16), a)
                env.step(ACTIONS[a_exec])
                nxt = env.observations.copy()
                term = env.terminated.copy()
                done = term | env.truncated
                cur_d = _progress(nxt)
                rew = _shaped_reward(prev_d, cur_d, term, env.rewards.copy())
                nxt_noisy = nxt + rng.normal(0.0, obs_noise, size=nxt.shape).astype(np.float32)
                for j in range(16):
                    obs_buf.append(o_in[j])
                    act_buf.append(int(a[j]))
                    rew_buf.append(float(rew[j]))
                    nxt_buf.append(nxt_noisy[j])
                    done_buf.append(float(done[j]))
                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed + rd * 100 + _)
                    nxt = env.observations.copy()
                obs = nxt
                prev_d = _progress(obs)
            ot = torch.as_tensor(np.asarray(obs_buf[-20000:]), device=device)
            at = torch.as_tensor(np.asarray(act_buf[-20000:]), device=device)
            rt = torch.as_tensor(np.asarray(rew_buf[-20000:]), device=device)
            nt = torch.as_tensor(np.asarray(nxt_buf[-20000:]), device=device)
            dt = torch.as_tensor(np.asarray(done_buf[-20000:]), device=device)
            for _ in range(120):
                idx = torch.randint(0, ot.shape[0], (BATCH_SIZE,), device=device)
                learner.update(ot[idx], at[idx], rt[idx], nt[idx], dt[idx])
    return learner


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[offline-matrix] device={device} level={LEVEL.name}", flush=True)

    # Build genuine teachers for suboptimal & perturbed datasets
    subopt_pol = _train_quick_ppo_policy(num_updates=25, seed=0, device=device)
    strong_pol = _train_quick_ppo_policy(num_updates=90, seed=1, device=device)

    def _rand_fn(o, rng):
        return rng.integers(0, NUM_ACTIONS, size=o.shape[0])

    def _pol_fn(pol):
        def _fn(o, rng):
            with torch.no_grad():
                logits = pol(torch.as_tensor(o, dtype=torch.float32, device=device))[0]
                return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
        return _fn

    ds_random = _collect_dataset(_rand_fn, DATASET_SIZE, seed=10)
    ds_subopt = _collect_dataset(_pol_fn(subopt_pol), DATASET_SIZE, seed=20)
    ds_expert = _collect_expert_route_dataset(DATASET_SIZE, seed=30)
    half = DATASET_SIZE // 2
    ds_mixed = {k: np.concatenate((ds_subopt[k][:half], ds_expert[k][:half]), axis=0) for k in ds_subopt}
    ds_perturbed = _collect_dataset(_pol_fn(strong_pol), DATASET_SIZE, seed=40, obs_noise=0.05, act_slip=0.10)

    datasets = {
        "random": ds_random,
        "suboptimal": ds_subopt,
        "expert": ds_expert,
        "mixed": ds_mixed,
    }

    matrix: dict[str, dict[str, dict]] = {}
    for ds_name, ds in datasets.items():
        matrix[ds_name] = {}
        for algo in ("BC", "CQL", "IQL", "BCQ"):
            seed_progs = []
            seed_max = []
            for s in range(NUM_SEEDS):
                learner = _train_offline(algo, ds, seed=100 + s, device=device)
                ev = _eval_policy(lambda o, l=learner: l.act(o, greedy=True), seed=200 + s)
                seed_progs.append(ev["mean_progress_m"])
                seed_max.append(ev["max_progress_m"])
            matrix[ds_name][algo] = {
                "mean_progress_m": round(float(np.mean(seed_progs)), 2),
                "std_progress_m": round(float(np.std(seed_progs)), 2),
                "peak_progress_m": round(float(np.max(seed_max)), 2),
                "per_seed": seed_progs,
            }
            print(f"  [{ds_name:10s}] {algo:4s} -> {matrix[ds_name][algo]['mean_progress_m']:5.2f} +/- {matrix[ds_name][algo]['std_progress_m']:4.2f} m", flush=True)

    # Perturbed regime: DAgger vs IQL vs O2O (evaluated under matching obs_noise=0.05, act_slip=0.10)
    matrix["perturbed"] = {}
    for algo in ("DAgger", "IQL", "O2O"):
        seed_progs, seed_max = [], []
        for s in range(NUM_SEEDS):
            if algo == "DAgger":
                learner = _run_dagger(strong_pol, ds_perturbed, seed=100 + s, device=device, obs_noise=0.05, act_slip=0.10)
            elif algo == "IQL":
                learner = _train_offline("IQL", ds_perturbed, seed=100 + s, device=device)
            else:
                learner = _run_o2o_iql(ds_perturbed, seed=100 + s, device=device, obs_noise=0.05, act_slip=0.10)
            ev = _eval_policy(lambda o, l=learner: l.act(o, greedy=True), seed=300 + s, obs_noise=0.05, act_slip=0.10)
            seed_progs.append(ev["mean_progress_m"])
            seed_max.append(ev["max_progress_m"])
        matrix["perturbed"][algo] = {
            "mean_progress_m": round(float(np.mean(seed_progs)), 2),
            "std_progress_m": round(float(np.std(seed_progs)), 2),
            "peak_progress_m": round(float(np.max(seed_max)), 2),
            "per_seed": seed_progs,
        }
        print(f"  [perturbed ] {algo:6s} -> {matrix['perturbed'][algo]['mean_progress_m']:5.2f} +/- {matrix['perturbed'][algo]['std_progress_m']:4.2f} m", flush=True)

    report = {
        "date": "2026-12-20",
        "experiment": "Offline RL & Perturbation Benchmark Matrix (Image 1) on genuine SMG1 sweet_sweet_original.json",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "dataset_size": DATASET_SIZE,
        "train_steps": TRAIN_STEPS,
        "num_seeds": NUM_SEEDS,
        "perturbation": {"obs_noise_std": 0.05, "action_slip_prob": 0.10},
        "matrix": matrix,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out = ROOT / "benchmarks" / "offline_rl_matrix_20261220.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out} ({report['wall_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
