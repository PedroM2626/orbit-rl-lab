"""Head-to-Head Model-Based World Model Benchmark: FullDreamer vs FullTDMPC2.

Evaluates complete DreamerV3 (Categorical RSSM + latent imagination actor-critic)
against complete TD-MPC2 (SimNorm implicit world model + 5-head TwoHot Q-ensemble
+ policy-guided MPPI latent planning, plus a prior-only ablation) on genuine SMG1
`levels/sweet_sweet_original.json` under matched real-environment budgets (3 seeds).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.dreamer_full import FullDreamerAgent
from mario_rl.env import BatchEnv
from mario_rl.tdmpc2_full import FullTDMPC2Agent
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
NUM_SEEDS = 3
N_ENVS = 16
SEQ_LEN = 16
ROUNDS = 36  # 16 * 16 * 36 = 9,216 real transitions per seed
WARMUP_ROUNDS = 4
UPDATES_PER_ROUND = 4
BATCH_SEQS = 24
EVAL_EPISODES = 16
EVAL_STEPS = 250


def _goal_pos() -> np.ndarray:
    doc = json.loads(LEVEL.read_text(encoding="utf-8-sig"))
    var = next(v for v in doc["variants"] if v["id"] == VARIANT)
    star = next(c for c in doc["collectibles"] if c["id"] == var["goal_star"])
    return np.asarray(star["position"], dtype=np.float32)


GOAL = _goal_pos()


def _dist_to_goal(obs: np.ndarray) -> np.ndarray:
    return np.linalg.norm(obs[:, :3] * 50.0 - GOAL[None, :], axis=-1)


def _shaped_reward(prev_d: np.ndarray, new_d: np.ndarray, raw_r: np.ndarray, done: np.ndarray) -> np.ndarray:
    progress = (prev_d - new_d).clip(-3.0, 3.0)
    return (0.5 * progress + raw_r - 0.5 * done.astype(np.float32)).astype(np.float32)


def _eval_dreamer(agent: FullDreamerAgent, seed: int) -> dict[str, float]:
    t0 = time.perf_counter()
    decisions = 0
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 1000) as env:
        env.reset(seed=seed + 1000)
        obs = env.observations.copy()
        start_d = _dist_to_goal(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        state, prev_a = None, None
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            a, state = agent.act_step(obs, state=state, prev_action=prev_a, greedy=True)
            decisions += 1
            prev_a = a
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _dist_to_goal(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    prog = start_d - best_d
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "eval_ms_per_decision": round(elapsed_ms / max(decisions, 1), 3),
    }


def _eval_tdmpc2(agent: FullTDMPC2Agent, seed: int, use_mppi: bool) -> dict[str, float]:
    t0 = time.perf_counter()
    decisions = 0
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 1000) as env:
        env.reset(seed=seed + 1000)
        obs = env.observations.copy()
        start_d = _dist_to_goal(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            a = agent.plan(obs, use_mppi=use_mppi)
            decisions += 1
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _dist_to_goal(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    prog = start_d - best_d
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "eval_ms_per_decision": round(elapsed_ms / max(decisions, 1), 3),
    }


def _run_dreamer(seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    agent = FullDreamerAgent(
        obs_dim=64,
        num_actions=NUM_ACTIONS,
        deter_dim=128,
        num_cats=8,
        cat_dim=8,
        hidden=128,
        imagination_horizon=12,
        device=device,
    )
    obs_buf, act_buf, rew_buf, done_buf = [], [], [], []
    last_metrics = {"wm_loss": 0.0, "kl_loss": 0.0, "actor_loss": 0.0}

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=N_ENVS, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _dist_to_goal(obs)
        state, prev_a = None, None

        for rd in range(ROUNDS):
            ro, ra, rr, rdone = [], [], [], []
            for _ in range(SEQ_LEN):
                if rd < WARMUP_ROUNDS:
                    a = np.random.randint(0, NUM_ACTIONS, size=(N_ENVS,))
                else:
                    a, state = agent.act_step(obs, state=state, prev_action=prev_a, greedy=False)
                prev_a = a
                env.step(ACTIONS[a])
                next_obs = env.observations.copy()
                done = (env.terminated | env.truncated)
                new_d = _dist_to_goal(next_obs)
                r = _shaped_reward(prev_d, new_d, env.rewards.copy(), done)

                ro.append(obs)
                ra.append(a)
                rr.append(r)
                rdone.append(done.astype(np.float32))

                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed * 10000 + rd * 100 + _)
                    next_obs = env.observations.copy()
                    new_d = _dist_to_goal(next_obs)
                    if state is not None:
                        mask = torch.as_tensor(1.0 - done.astype(np.float32), device=device).view(-1, 1)
                        state = (state[0] * mask, state[1] * mask)
                obs = next_obs
                prev_d = new_d

            # Store sequences [N_ENVS, SEQ_LEN, ...]
            obs_buf.append(np.stack(ro, axis=1))
            act_buf.append(np.stack(ra, axis=1))
            rew_buf.append(np.stack(rr, axis=1))
            done_buf.append(np.stack(rdone, axis=1))

            if rd >= WARMUP_ROUNDS:
                all_o = np.concatenate(obs_buf[-32:], axis=0)
                all_a = np.concatenate(act_buf[-32:], axis=0)
                all_r = np.concatenate(rew_buf[-32:], axis=0)
                all_d = np.concatenate(done_buf[-32:], axis=0)
                for _ in range(UPDATES_PER_ROUND):
                    idx = np.random.randint(0, len(all_o), size=BATCH_SEQS)
                    last_metrics = agent.update(
                        torch.as_tensor(all_o[idx], dtype=torch.float32, device=device),
                        torch.as_tensor(all_a[idx], dtype=torch.long, device=device),
                        torch.as_tensor(all_r[idx], dtype=torch.float32, device=device),
                        torch.as_tensor(all_d[idx], dtype=torch.float32, device=device),
                    )

    train_s = time.perf_counter() - t0
    ev = _eval_dreamer(agent, seed)
    return {
        "seed": seed,
        **ev,
        "train_time_s": round(train_s, 2),
        "final_wm_loss": round(float(last_metrics.get("wm_loss", 0.0)), 4),
    }


def _run_tdmpc2(seed: int, device: torch.device) -> tuple[dict[str, float], dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    horizon_train = 5
    agent = FullTDMPC2Agent(
        obs_dim=64,
        num_actions=NUM_ACTIONS,
        latent_dim=128,
        hidden=128,
        num_q=5,
        num_bins=65,
        plan_horizon=4,
        num_samples=64,
        num_pi_trajs=16,
        num_elites=12,
        mppi_iters=3,
        device=device,
    )
    obs_buf, act_buf, rew_buf, done_buf = [], [], [], []
    last_metrics = {"wm_loss": 0.0, "cons_loss": 0.0, "q_loss": 0.0}

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=N_ENVS, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _dist_to_goal(obs)

        for rd in range(ROUNDS):
            ro = [obs.copy()]
            ra, rr, rdone = [], [], []
            for t in range(SEQ_LEN):
                if rd < WARMUP_ROUNDS:
                    a = np.random.randint(0, NUM_ACTIONS, size=(N_ENVS,))
                else:
                    # Use MPPI planning for online collection (with 10% epsilon exploration)
                    a = agent.plan(obs, use_mppi=True)
                    expl = np.random.rand(N_ENVS) < 0.10
                    if np.any(expl):
                        a = np.where(expl, np.random.randint(0, NUM_ACTIONS, size=(N_ENVS,)), a)
                env.step(ACTIONS[a])
                next_obs = env.observations.copy()
                done = (env.terminated | env.truncated)
                new_d = _dist_to_goal(next_obs)
                r = _shaped_reward(prev_d, new_d, env.rewards.copy(), done)

                ra.append(a)
                rr.append(r)
                rdone.append(done.astype(np.float32))
                ro.append(next_obs.copy())

                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed * 10000 + rd * 100 + t)
                    obs = env.observations.copy()
                    prev_d = _dist_to_goal(obs)
                else:
                    obs = next_obs
                    prev_d = new_d

            # Slice valid H-step windows (obs_seq: [B, H+1, D], act/rew/done: [B, H])
            o_arr = np.stack(ro, axis=1)  # [N_ENVS, SEQ_LEN+1, 64]
            a_arr = np.stack(ra, axis=1)  # [N_ENVS, SEQ_LEN]
            r_arr = np.stack(rr, axis=1)
            d_arr = np.stack(rdone, axis=1)
            for s in range(0, SEQ_LEN - horizon_train + 1, 2):
                obs_buf.append(o_arr[:, s : s + horizon_train + 1])
                act_buf.append(a_arr[:, s : s + horizon_train])
                rew_buf.append(r_arr[:, s : s + horizon_train])
                done_buf.append(d_arr[:, s : s + horizon_train])

            if rd >= WARMUP_ROUNDS:
                all_o = np.concatenate(obs_buf[-192:], axis=0)
                all_a = np.concatenate(act_buf[-192:], axis=0)
                all_r = np.concatenate(rew_buf[-192:], axis=0)
                all_d = np.concatenate(done_buf[-192:], axis=0)
                for _ in range(UPDATES_PER_ROUND):
                    idx = np.random.randint(0, len(all_o), size=BATCH_SEQS * 2)
                    last_metrics = agent.update(
                        torch.as_tensor(all_o[idx], dtype=torch.float32, device=device),
                        torch.as_tensor(all_a[idx], dtype=torch.long, device=device),
                        torch.as_tensor(all_r[idx], dtype=torch.float32, device=device),
                        torch.as_tensor(all_d[idx], dtype=torch.float32, device=device),
                    )

    train_s = time.perf_counter() - t0
    ev_mppi = _eval_tdmpc2(agent, seed, use_mppi=True)
    ev_prior = _eval_tdmpc2(agent, seed, use_mppi=False)
    base = {
        "seed": seed,
        "train_time_s": round(train_s, 2),
        "final_wm_loss": round(float(last_metrics.get("wm_loss", 0.0)), 4),
    }
    return {**base, **ev_mppi}, {**base, **ev_prior}


def _agg(rows: list[dict[str, float]]) -> dict[str, object]:
    mp = [r["mean_progress_m"] for r in rows]
    xp = [r["max_progress_m"] for r in rows]
    ts = [r["train_time_s"] for r in rows]
    ms = [r["eval_ms_per_decision"] for r in rows]
    return {
        "mean_progress_m": round(float(np.mean(mp)), 2),
        "std_progress_m": round(float(np.std(mp)), 2),
        "max_progress_m": round(float(np.max(xp)), 2),
        "mean_train_time_s": round(float(np.mean(ts)), 2),
        "mean_eval_ms_per_decision": round(float(np.mean(ms)), 3),
        "seeds": rows,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Dreamer vs TD-MPC2] device={device}, transitions/seed={N_ENVS * SEQ_LEN * ROUNDS}")
    dreamer_rows, tdmpc2_mppi_rows, tdmpc2_prior_rows = [], [], []
    for seed in range(NUM_SEEDS):
        dr = _run_dreamer(seed, device)
        dreamer_rows.append(dr)
        print(f"  seed={seed} FullDreamer: mean={dr['mean_progress_m']:.2f}m max={dr['max_progress_m']:.2f}m ({dr['train_time_s']:.1f}s)")
        tm, tp = _run_tdmpc2(seed, device)
        tdmpc2_mppi_rows.append(tm)
        tdmpc2_prior_rows.append(tp)
        print(
            f"  seed={seed} FullTDMPC2(MPPI): mean={tm['mean_progress_m']:.2f}m max={tm['max_progress_m']:.2f}m | "
            f"Prior-only: mean={tp['mean_progress_m']:.2f}m ({tm['train_time_s']:.1f}s)"
        )

    report = {
        "benchmark": "dreamer_vs_tdmpc2_head_to_head",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "action_space": f"compact21 ({NUM_ACTIONS} discrete actions)",
        "real_transitions_per_seed": N_ENVS * SEQ_LEN * ROUNDS,
        "num_seeds": NUM_SEEDS,
        "device": str(device),
        "methods": {
            "FullDreamer": _agg(dreamer_rows),
            "FullTDMPC2_MPPI": _agg(tdmpc2_mppi_rows),
            "FullTDMPC2_PriorOnly": _agg(tdmpc2_prior_rows),
        },
    }
    out_path = ROOT / "benchmarks" / "dreamer_vs_tdmpc2_20261220.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
