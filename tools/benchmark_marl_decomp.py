"""MARL Value-Decomposition & Counterfactual Benchmark on Orbit's `MarlBatchEnv`.

Compares all five multi-agent algorithms across 3 seeds on `levels/tutorial.json`
in both `coop_switch` (cooperative multi-switch unlock) and `race` modes:
  - IDQN  (Independent Double-DQN)
  - VDN   (Value-Decomposition Networks)
  - QMIX  (Monotonic Hypernetwork Mixing)
  - QPLEX (Duplex Dueling IGM Mixing)
  - COMA  (Counterfactual Multi-Agent Policy Gradients)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.marl import MarlBatchEnv, MarlConfig
from mario_rl.marl_value_decomp import COMALearner, MarlReplayBuffer, ValueDecompMARLLearner

LEVEL = ROOT / "levels" / "tutorial.json"
ALGOS = ("idqn", "vdn", "qmix", "qplex", "coma")
MODES = ("coop_switch", "race")
NUM_SEEDS = 3
NUM_ARENAS = 16
NUM_AGENTS = 4
TRAIN_STEPS = 240
EVAL_STEPS = 180


def _run_one(algo: str, mode: str, seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = MarlConfig(
        level=LEVEL,
        mode=mode,
        num_arenas=NUM_ARENAS,
        num_agents=NUM_AGENTS,
        max_steps=180,
        step_repeat=2,
        action_preset="compact21",
        use_gpu=False,
        seed=seed,
    )
    t0 = time.perf_counter()
    with MarlBatchEnv(cfg) as env:
        obs_t, state_t = env.reset(seed=seed)
        obs = obs_t.cpu().numpy()
        state = state_t.cpu().numpy()
        obs_dim = obs.shape[-1]
        state_dim = state.shape[-1]
        num_actions = env.num_actions

        if algo == "coma":
            learner = COMALearner(obs_dim, state_dim, NUM_AGENTS, num_actions, hidden=128, device=device)
        else:
            learner = ValueDecompMARLLearner(algo, obs_dim, state_dim, NUM_AGENTS, num_actions, hidden=128, device=device)

        replay = MarlReplayBuffer(capacity=16384, num_agents=NUM_AGENTS, obs_dim=obs_dim, state_dim=state_dim)
        train_team_returns = []
        ep_ret = np.zeros(NUM_ARENAS, dtype=np.float32)

        for step in range(TRAIN_STEPS):
            eps = max(0.05, 0.5 * (1.0 - step / TRAIN_STEPS))
            if algo == "coma":
                acts = learner.act(obs, greedy=False)
            else:
                acts = learner.act(obs, epsilon=eps)
            out = env.step(torch.as_tensor(acts, dtype=torch.long))
            nxt_obs = out["next_obs"].cpu().numpy()
            nxt_state = out["next_global_state"].cpu().numpy()
            rew = out["rewards"].cpu().numpy()
            done = out["done"].cpu().numpy().astype(bool)
            ep_ret += rew.sum(axis=-1)
            replay.add_batch(obs, state, acts, rew, nxt_obs, nxt_state, done)

            if np.any(done):
                for idx in np.flatnonzero(done):
                    train_team_returns.append(float(ep_ret[idx]))
                    ep_ret[idx] = 0.0

            obs = out["obs"].cpu().numpy()
            state = out["global_state"].cpu().numpy()
            if replay.size >= 256 and step % 2 == 0:
                for _ in range(2):
                    learner.update(replay.sample(128, device))

        # Frozen greedy evaluation
        obs_t, state_t = env.reset(seed=seed + 999)
        obs = obs_t.cpu().numpy()
        eval_ret = np.zeros(NUM_ARENAS, dtype=np.float32)
        done_mask = np.zeros(NUM_ARENAS, dtype=bool)
        wins = np.zeros(NUM_ARENAS, dtype=bool)
        for _ in range(EVAL_STEPS):
            if np.all(done_mask):
                break
            acts = learner.act(obs, greedy=True) if algo == "coma" else learner.act(obs, epsilon=0.0)
            out = env.step(torch.as_tensor(acts, dtype=torch.long))
            rew = out["rewards"].cpu().numpy()
            eval_ret += np.where(done_mask, 0.0, rew.sum(axis=-1))
            w = out["winners"].cpu().numpy().any(axis=-1)
            wins |= (~done_mask) & w
            done_mask |= out["done"].cpu().numpy().astype(bool)
            obs = out["obs"].cpu().numpy()

    return {
        "eval_team_return": round(float(np.mean(eval_ret)), 2),
        "train_mean_return": round(float(np.mean(train_team_returns[-32:])) if train_team_returns else float(np.mean(ep_ret)), 2),
        "unlock_or_win_rate": round(float(np.mean(wins)), 3),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[marl-decomp] device={device} level={LEVEL.name}", flush=True)
    summary: dict[str, dict] = {}
    for mode in MODES:
        summary[mode] = {}
        for algo in ALGOS:
            runs = [_run_one(algo, mode, seed=42 + s, device=device) for s in range(NUM_SEEDS)]
            rets = [r["eval_team_return"] for r in runs]
            rates = [r["unlock_or_win_rate"] for r in runs]
            summary[mode][algo] = {
                "mean_eval_team_return": round(float(np.mean(rets)), 2),
                "std_eval_team_return": round(float(np.std(rets)), 2),
                "mean_unlock_or_win_rate": round(float(np.mean(rates)), 3),
                "per_seed_return": rets,
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 2),
            }
            print(
                f"  [{mode:11s}] {algo:5s} -> return={summary[mode][algo]['mean_eval_team_return']:7.2f} +/- {summary[mode][algo]['std_eval_team_return']:5.2f} | rate={summary[mode][algo]['mean_unlock_or_win_rate']:.3f}",
                flush=True,
            )

    report = {
        "date": "2026-12-20",
        "experiment": "MARL Value Decomposition & Counterfactual Benchmark (IDQN, VDN, QMIX, QPLEX, COMA)",
        "level": "levels/tutorial.json",
        "num_arenas": NUM_ARENAS,
        "num_agents": NUM_AGENTS,
        "num_seeds": NUM_SEEDS,
        "results": summary,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out = ROOT / "benchmarks" / "marl_value_decomp_20261220.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out} ({report['wall_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
