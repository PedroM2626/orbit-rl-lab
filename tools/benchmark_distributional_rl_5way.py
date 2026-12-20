"""5-Way Distributional & Value-Based RL Benchmark:
QR-DQN vs IQN vs Rainbow vs BTR (Official VIPTankz) vs BTR (smg-rl / mario64ds-rl).

Evaluates all five algorithms on genuine SMG1 `levels/sweet_sweet_original.json`
under identical environment interaction budgets, 3-step Prioritized Experience Replay
(`N=3, alpha=0.2`), replay ratio, and frozen greedy evaluation (3 seeds each).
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

from mario_rl.distributional_rl import DistRLAlgo, DistributionalRLLearner, NStepPERBuffer
from mario_rl.env import BatchEnv
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
NUM_SEEDS = 3
N_ENVS = 32
TOTAL_ENV_STEPS = 625  # 32 * 625 = 20,000 real transitions per seed
WARMUP_STEPS = 32  # 1,024 transitions warm-up
BATCH_SIZE = 128
EVAL_EPISODES = 16
EVAL_STEPS = 250

ALGOS: tuple[DistRLAlgo, ...] = (
    "qrdqn",
    "iqn",
    "rainbow",
    "btr_official",
    "btr_smg_ds",
)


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


def _eval_learner(learner: DistributionalRLLearner, seed: int) -> dict[str, float]:
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 2000) as env:
        env.reset(seed=seed + 2000)
        obs = env.observations.copy()
        start_d = _dist_to_goal(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        q_means = []
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            if len(q_means) < 20:
                with torch.no_grad():
                    q_vals = learner.q_values(
                        torch.as_tensor(obs, dtype=torch.float32, device=learner.device),
                        target=False,
                        eval_mode=True,
                    )
                    q_means.append(float(q_vals.max(dim=-1).values.mean().item()))
            a = learner.act(obs, epsilon=0.0, greedy=True)
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _dist_to_goal(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    prog = start_d - best_d
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "eval_mean_max_q": round(float(np.mean(q_means)) if q_means else 0.0, 3),
    }


def _run_one(algo: DistRLAlgo, seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    learner = DistributionalRLLearner(
        algo=algo,
        obs_dim=64,
        num_actions=NUM_ACTIONS,
        hidden=192,
        lr=3e-4,
        gamma=0.99,
        device=device,
    )
    buf = NStepPERBuffer(
        capacity=25_000,
        obs_dim=64,
        num_envs=N_ENVS,
        n_step=3,
        gamma=0.99,
        alpha=0.2,
    )

    last_loss = 0.0
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=N_ENVS, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _dist_to_goal(obs)

        for step in range(TOTAL_ENV_STEPS):
            frac = step / max(TOTAL_ENV_STEPS - 1, 1)
            eps = 1.0 - 0.95 * min(1.0, frac * 1.4)  # decays 1.0 -> 0.05 for non-NoisyNet algos
            if step < WARMUP_STEPS:
                acts = np.random.randint(0, NUM_ACTIONS, size=(N_ENVS,))
            else:
                acts = learner.act(obs, epsilon=eps, greedy=False)

            env.step(ACTIONS[acts])
            next_obs = env.observations.copy()
            done = (env.terminated | env.truncated)
            new_d = _dist_to_goal(next_obs)
            rew = _shaped_reward(prev_d, new_d, env.rewards.copy(), done)
            buf.add_batch(obs, acts, rew, next_obs, done)

            if np.any(done):
                env.reset_done(done.astype(np.uint8), seed=seed * 50000 + step)
                obs = env.observations.copy()
                prev_d = _dist_to_goal(obs)
            else:
                obs = next_obs
                prev_d = new_d

            if step >= WARMUP_STEPS and buf.size >= BATCH_SIZE:
                beta = 0.4 + 0.6 * frac
                batch = buf.sample(BATCH_SIZE, device=device, beta=beta)
                loss, prios = learner.update(batch)
                buf.update_priorities(batch["idx"], prios)
                last_loss = loss

    train_s = time.perf_counter() - t0
    ev = _eval_learner(learner, seed)
    return {
        "seed": seed,
        **ev,
        "final_loss": round(float(last_loss), 4),
        "train_time_s": round(train_s, 2),
    }


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[5-Way Distributional RL] device={device}, transitions/seed={N_ENVS * TOTAL_ENV_STEPS}")
    results: dict[str, object] = {}

    for algo in ALGOS:
        rows = []
        for seed in range(NUM_SEEDS):
            r = _run_one(algo, seed, device)
            rows.append(r)
            print(
                f"  {algo:13s} seed={seed}: mean={r['mean_progress_m']:.2f}m max={r['max_progress_m']:.2f}m "
                f"Q={r['eval_mean_max_q']:.2f} ({r['train_time_s']:.1f}s)"
            )
        mp = [r["mean_progress_m"] for r in rows]
        xp = [r["max_progress_m"] for r in rows]
        qs = [r["eval_mean_max_q"] for r in rows]
        ts = [r["train_time_s"] for r in rows]
        results[algo] = {
            "mean_progress_m": round(float(np.mean(mp)), 2),
            "std_progress_m": round(float(np.std(mp)), 2),
            "max_progress_m": round(float(np.max(xp)), 2),
            "mean_eval_max_q": round(float(np.mean(qs)), 3),
            "mean_train_time_s": round(float(np.mean(ts)), 2),
            "seeds": rows,
        }

    report = {
        "benchmark": "distributional_rl_5way_including_btr_variants",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "action_space": f"compact21 ({NUM_ACTIONS} discrete actions)",
        "real_transitions_per_seed": N_ENVS * TOTAL_ENV_STEPS,
        "n_step": 3,
        "per_alpha": 0.2,
        "num_seeds": NUM_SEEDS,
        "device": str(device),
        "btr_variant_differences": {
            "btr_official": "VIPTankz/BTR (Clark et al. 2024): SpectralNorm encoder, unclamped NoisyLinear, IQN taus=8, double_q=False, Munchausen (alpha=0.9, temp=0.03), hard target replace=100, Adam(eps=1.5e-4)",
            "btr_smg_ds": "smg-rl / mario64ds-rl src/btr.py: LayerNorm on encoder & dueling heads, clamped NoisyLinear sigma_min=0.05, Double-IQN taus=16, Munchausen (alpha=0.9, temp=0.03), soft Polyak EMA tau=0.005, AdamW(wd=1e-4)",
        },
        "algorithms": results,
    }
    out_path = ROOT / "benchmarks" / "distributional_rl_5way_20261220.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
