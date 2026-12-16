"""Unified cross-project benchmark runner matching the three sibling repositories:

1. `RL-Experiments-Lab`: 5-seed multi-arm GPU PPO action-head summary (IQM, 95% bootstrap
   CI, dual stochastic/deterministic unseen-seed eval, action collapse detection).
2. `mario64ds-rl`: strict native goal-completion verification comparing matched-budget
   value-based IQN (`mario_rl.value_learning`) vs on-policy PPO (`flat:compact21` and `factorized`).
3. `rl-multi_marl-competition`: multi-agent tournament summary (`IPPO` vs `MAPPO` vs
   `CommMAPPO` vs `Random`) with Bradley-Terry Elo, payoff matrix, and Wilson 95% CIs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import ActionHeadPolicy, controls_to_held
from mario_rl.cross_project_protocol import (
    action_collapse_metrics,
    compare_value_vs_ppo_table,
    strict_completion_summary,
)
from mario_rl.env import BatchEnv
from mario_rl.value_learning import QuantileQ, Replay, munchausen_target, quantile_loss
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import train_sunshine_secret_pure_rl as sun


@torch.no_grad()
def _eval_iqn_strict(
    net: QuantileQ,
    level: Path,
    variant: str,
    goal_pos: np.ndarray,
    *,
    preset: str,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    episodes: int,
    eval_seed: int,
    deterministic: bool,
    repeat: int = 2,
    max_decisions: int = 800,
    max_steps: int = 2400,
) -> dict[str, object]:
    table = action_table(preset)
    first_np = table[:, :5]
    held_np = first_np.copy()
    held_np[:, [2, 4]] = 0.0
    device = next(net.parameters()).device

    ep_records = [
        {"success": False, "terminated": False, "truncated": False, "return": 0.0, "length": 0}
        for _ in range(episodes)
    ]
    done = np.zeros(episodes, dtype=bool)
    counts = np.zeros(len(table), dtype=np.int64)
    rng = np.random.default_rng(eval_seed)

    net.eval()
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        env.reset(eval_seed)
        feat = sun.Featurizer(episodes, max_steps)
        for _ in range(max_decisions):
            obs = (feat(env) - obs_mean) / obs_std
            q_vals = net.expected(torch.from_numpy(obs).to(device), quantiles=32, deterministic=True)
            acts = q_vals.argmax(dim=-1).cpu().numpy()
            if not deterministic:
                eps_mask = rng.random(episodes) < 0.05
                if eps_mask.any():
                    acts[eps_mask] = rng.integers(0, len(table), size=int(eps_mask.sum()))
            live = ~done
            for a in acts[live]:
                counts[int(a)] += 1
            _, rew, term, trunc, _ = env.step_repeat(first_np[acts], held_np[acts], repeat)
            for i in np.flatnonzero(live):
                ep_records[i]["return"] += float(rew[i])
                ep_records[i]["length"] += 1
                if term[i] or trunc[i]:
                    win = bool(term[i] and not trunc[i] and env.state(int(i)).get("success", False))
                    ep_records[i].update(terminated=bool(term[i]), truncated=bool(trunc[i]), success=win)
                    done[i] = True
            if done.all():
                break
        for i in np.flatnonzero(~done):
            ep_records[i]["truncated"] = True

    summary = strict_completion_summary(ep_records)
    collapse = action_collapse_metrics(counts, len(table))
    return {
        "completion_rate": float(summary["completion_rate"]),
        "timeout_survival_rate": float(summary["timeout_survival_rate"]),
        "mean_return": float(summary["mean_return"]),
        "action_collapse": collapse,
    }


def train_value_iqn_matched(
    level: Path,
    variant: str,
    *,
    budget_controls: int,
    seed: int = 42,
    num_envs: int = 16,
    repeat: int = 2,
    preset: str = "compact21",
    eval_episodes: int = 24,
) -> dict[str, object]:
    """Matched-budget BTR/IQN baseline on CPU `BatchEnv` using `mario_rl.value_learning`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    table = action_table(preset)
    first_np = table[:, :5]
    held_np = first_np.copy()
    held_np[:, [2, 4]] = 0.0

    with tempfile.TemporaryDirectory(prefix="orbit_iqn_") as tmp:
        derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(level, variant, Path(tmp))
        obs_dim = sun.FEATURE_DIM
        net = QuantileQ((obs_dim,), len(table), hidden=192, spectral=False, noisy=True).to(device)
        target = QuantileQ((obs_dim,), len(table), hidden=192, spectral=False, noisy=True).to(device)
        target.load_state_dict(net.state_dict())
        target.eval()
        opt = torch.optim.Adam(net.parameters(), lr=2.5e-4, eps=1.5e-4)
        replay = Replay(capacity=min(65536, max(4096, budget_controls // 2)), shape=(obs_dim,), alpha=0.2)

        obs_sum = np.zeros(obs_dim, dtype=np.float64)
        obs_sq = np.zeros(obs_dim, dtype=np.float64)
        obs_n = 0

        total_decisions = max(1, budget_controls // repeat)
        n_steps = max(1, total_decisions // num_envs)
        t0 = time.perf_counter()

        with BatchEnv(derived, variant=chosen_var, num_envs=num_envs, seed=seed) as env:
            env.reset(seed)
            feat = sun.Featurizer(num_envs, max_steps)
            obs = feat(env)
            best_dist = np.linalg.norm(env.observations[:, :3] * 50.0 - goal_np, axis=1)

            for step in range(n_steps):
                obs_sum += obs.sum(axis=0)
                obs_sq += np.square(obs).sum(axis=0)
                obs_n += num_envs
                mean = (obs_sum / max(obs_n, 1)).astype(np.float32)
                std = np.sqrt(np.maximum(obs_sq / max(obs_n, 1) - mean**2, 1e-4)).astype(np.float32)

                norm_obs = (obs - mean) / std
                if step < min(64, n_steps // 10) or rng.random() < max(0.05, 0.35 * (1.0 - step / n_steps)):
                    acts = rng.integers(0, len(table), size=num_envs)
                else:
                    net.reset_noise()
                    with torch.no_grad():
                        q = net.expected(torch.from_numpy(norm_obs).to(device), quantiles=16)
                        acts = q.argmax(dim=-1).cpu().numpy()

                nxt_raw, reward, term, trunc, _ = env.step_repeat(first_np[acts], held_np[acts], repeat)
                pos = nxt_raw[:, :3] * 50.0
                dist = np.linalg.norm(pos - goal_np, axis=1)
                gain = np.where((nxt_raw[:, 12] > 0.5) & ~(term | trunc), np.clip(best_dist - dist, 0.0, 2.0), 0.0)
                shaped_r = reward + 0.1 * gain
                best_dist = np.where(term | trunc, np.linalg.norm(pos - goal_np, axis=1), np.minimum(best_dist, dist))

                done = term | trunc
                # Inspect featurized next state BEFORE reset
                nxt_obs = feat(env)
                norm_nxt = (nxt_obs - mean) / std
                for i in range(num_envs):
                    disc = 0.0 if term[i] else 0.99
                    replay.add((norm_obs[i], int(acts[i]), float(shaped_r[i]), norm_nxt[i], disc))

                if done.any():
                    env.reset_done(done, seed=seed + step * num_envs + 99)
                    nxt_obs = feat(env)
                    best_dist[done] = np.linalg.norm(env.observations[done, :3] * 50.0 - goal_np, axis=1)
                obs = nxt_obs

                if replay.size >= 512 and step % 4 == 0:
                    idxs, (s_np, a_np, r_np, ns_np, d_np, w_np) = replay.sample(64, 0.4, rng)
                    s_b = torch.from_numpy(s_np).to(device)
                    a_b = torch.from_numpy(a_np).to(device)
                    r_b = torch.from_numpy(r_np).to(device)
                    ns_b = torch.from_numpy(ns_np).to(device)
                    d_b = torch.from_numpy(d_np).to(device)
                    w_b = torch.from_numpy(w_np).to(device)

                    taus = torch.rand(64, 16, device=device)
                    pred = net(s_b, taus).gather(2, a_b[:, None, None].expand(64, 16, 1)).squeeze(-1)
                    with torch.no_grad():
                        cur_q = net.expected(s_b, quantiles=16)
                        nxt_taus = torch.rand(64, 16, device=device)
                        nxt_quantiles = target(ns_b, nxt_taus)
                        tgt = munchausen_target(cur_q, nxt_quantiles, a_b, r_b, d_b)
                    td = quantile_loss(pred, tgt, taus)
                    loss = (w_b * td).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    replay.priorities(idxs, td.detach().abs().cpu().numpy() + 1e-4)

                if step % 200 == 0 and step > 0:
                    target.load_state_dict(net.state_dict())

        elapsed_s = time.perf_counter() - t0
        actual_controls = n_steps * num_envs * repeat
        mean = (obs_sum / max(obs_n, 1)).astype(np.float32)
        std = np.sqrt(np.maximum(obs_sq / max(obs_n, 1) - mean**2, 1e-4)).astype(np.float32)

        unseen_seed = seed + 1000
        det_ev = _eval_iqn_strict(
            net, level, chosen_var, goal_np, preset=preset, obs_mean=mean, obs_std=std,
            episodes=eval_episodes, eval_seed=unseen_seed, deterministic=True, repeat=repeat,
            max_steps=max_steps,
        )
        stoch_ev = _eval_iqn_strict(
            net, level, chosen_var, goal_np, preset=preset, obs_mean=mean, obs_std=std,
            episodes=eval_episodes, eval_seed=unseen_seed, deterministic=False, repeat=repeat,
            max_steps=max_steps,
        )

    return {
        "name": f"iqn_munchausen:{preset}",
        "family": "value_based_iqn",
        "budget_controls": int(actual_controls),
        "controls_per_sec": round(actual_controls / max(elapsed_s, 1e-6), 1),
        "det_completion_rate": det_ev["completion_rate"],
        "stoch_completion_rate": stoch_ev["completion_rate"],
        "det_mean_return": det_ev["mean_return"],
        "deterministic": det_ev,
        "stochastic": stoch_ev,
    }


def run_cross_project(args) -> dict[str, object]:
    action_report = json.loads(args.action_report.read_text(encoding="utf-8"))
    marl_report = json.loads(args.marl_report.read_text(encoding="utf-8"))

    # Track 1: RL-Experiments-Lab digest from the 5-seed action-space GPU benchmark
    track1 = {}
    for lvl in action_report["levels"]:
        if lvl.get("retail_local_only"):
            continue
        arms_summary = {}
        for arm_name, arm_data in lvl["arms"].items():
            arms_summary[arm_name] = {
                "logits": arm_data["total_logits"],
                "det_iqm_success": arm_data["dual_eval"]["deterministic"]["success_rate_iqm"],
                "det_ci95": arm_data["dual_eval"]["deterministic"]["success_rate_ci95"],
                "stoch_iqm_success": arm_data["dual_eval"]["stochastic"]["success_rate_iqm"],
                "det_norm_entropy": arm_data["mean_det_norm_entropy"],
                "collapsed_seeds": arm_data["collapsed_seeds_det"],
            }
        track1[lvl["level_name"]] = arms_summary

    # Track 2: mario64ds-rl strict-completion value-vs-PPO parity on levels/tutorial.json
    level = ROOT / "levels" / "tutorial.json"
    with tempfile.TemporaryDirectory(prefix="orbit_t2_") as tmp:
        tmp_dir = Path(tmp)
        matched_controls = args.matched_budget_controls
        num_envs_ppo = 256
        steps_ppo = 32
        repeat = 2
        updates_ppo = max(1, matched_controls // (num_envs_ppo * steps_ppo * repeat))
        actual_ppo_budget = updates_ppo * num_envs_ppo * steps_ppo * repeat

        print(f"[track2-mario64ds] Running matched-budget ({actual_ppo_budget} controls) IQN vs PPO...", flush=True)
        iqn_arm = train_value_iqn_matched(
            level, "", budget_controls=actual_ppo_budget, seed=42, eval_episodes=24
        )
        ppo_rows = []
        for arm_name in ("flat:compact21", "factorized"):
            row = bas.train_single_run(
                level, "", arm_name, seed=42,
                num_envs=num_envs_ppo, steps=steps_ppo, updates=updates_ppo,
                epochs=3, minibatch=min(2048, num_envs_ppo * steps_ppo), hidden=256,
                lr=3e-4, entropy_coef=0.01, gamma=0.995, lam=0.95, clip=0.2,
                repeat=repeat, idle_steps=300, eval_episodes=24, work_dir=tmp_dir / arm_name.replace(":", "_"),
            )
            ppo_rows.append(
                {
                    "name": f"ppo:{arm_name}",
                    "family": "on_policy_ppo",
                    "budget_controls": row["controls"],
                    "controls_per_sec": row["controls_per_sec"],
                    "det_completion_rate": row["deterministic_eval"]["success_rate"],
                    "stoch_completion_rate": row["stochastic_eval"]["success_rate"],
                    "det_mean_return": row["deterministic_eval"]["mean_return"],
                }
            )
    track2_table = compare_value_vs_ppo_table([iqn_arm, *ppo_rows])

    # Track 3: rl-multi_marl-competition Elo + Payoff summary from marl_report
    race_t = marl_report["competitive_race_study"]["tournament"]
    track3 = {
        "mode": race_t["mode"],
        "level": race_t["level"],
        "matches_per_pair": race_t["matches_per_pair"],
        "bradley_terry_elo": race_t["bradley_terry_elo"],
        "payoff_matrix": race_t["payoff_matrix"],
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "track_1_rl_experiments_lab": track1,
        "track_2_mario64ds_value_vs_ppo": {
            "level": level.name,
            "strict_native_success_only": True,
            "comparison_table": track2_table,
        },
        "track_3_marl_competition": track3,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action-report", type=Path, default=ROOT / "benchmarks" / "action_space_gpu_20261216.json")
    p.add_argument("--marl-report", type=Path, default=ROOT / "benchmarks" / "marl_benchmark_20261216.json")
    p.add_argument("--matched-budget-controls", type=int, default=655360)
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "cross_project_protocol_20261216.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = run_cross_project(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved cross-project benchmark report to {args.out}")


if __name__ == "__main__":
    main()
