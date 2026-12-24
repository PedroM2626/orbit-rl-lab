"""Fair matched-budget multi-seed comparison between PPO and BTR (Clark et al. 2024/2025).

Enforces identical physical budgets (`controls`), observations (95-float native + 20 body
rays + clock harmonics), `step_repeat = 2`, grounded-progress reward shaping, seeds, and
strict unseen-seed (`seed + 1000`) native star-completion evaluation across:
  1. `ppo:compact21`   — on-policy PPO with monolithic Discrete(21) head (truncation-aware GAE)
  2. `ppo:factorized`  — on-policy PPO with MultiDiscrete([9,2,2,2]) factorized head
  3. `btr:compact21`   — off-policy BTR (`ValueAgent`: IQN + Munchausen + 3-step PER +
                         NoisyLinear + spectral normalization) on CUDA with matched controls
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.cross_project_protocol import (
    action_collapse_metrics,
    dual_eval_summary,
    strict_completion_summary,
)
from mario_rl.env import BatchEnv
from mario_rl.value_learning import NStep, Replay, ValueAgent, ValueConfig
from mario_rl.value_tensor import TensorNStep, TensorReplay, TensorValueAgent
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import train_sunshine_secret_pure_rl as sun


@torch.no_grad()
def evaluate_btr_strict(
    agent: ValueAgent,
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
    max_decisions: int = 1000,
    max_steps: int = 2400,
) -> dict[str, object]:
    table = action_table(preset)
    first_np = table[:, :5]
    held_np = first_np.copy()
    held_np[:, [2, 4]] = 0.0

    records = [
        {"success": False, "terminated": False, "truncated": False, "return": 0.0, "length": 0}
        for _ in range(episodes)
    ]
    closest = np.full(episodes, np.inf, dtype=np.float64)
    done = np.zeros(episodes, dtype=bool)
    counts = np.zeros(len(table), dtype=np.int64)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(eval_seed)
        with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
            env.reset(eval_seed)
            feat = sun.Featurizer(episodes, max_steps)
            pos0 = env.observations[:, :3] * 50.0
            closest = np.minimum(closest, np.linalg.norm(pos0 - goal_pos, axis=1))
            for _ in range(max_decisions):
                norm_obs = np.clip((feat(env) - obs_mean) / obs_std, -10.0, 10.0).astype(np.float32)
                acts = agent.act(norm_obs, deterministic=deterministic)
                live = ~done
                for a in acts[live]:
                    counts[int(a)] += 1
                _, rew, term, trunc, _ = env.step_repeat(first_np[acts], held_np[acts], repeat)
                pos = env.observations[:, :3] * 50.0
                closest[live] = np.minimum(closest[live], np.linalg.norm(pos[live] - goal_pos, axis=1))
                for i in np.flatnonzero(live):
                    records[i]["return"] += float(rew[i])
                    records[i]["length"] += 1
                    if term[i] or trunc[i]:
                        win = bool(term[i] and not trunc[i] and env.state(int(i)).get("success", False))
                        records[i].update(terminated=bool(term[i]), truncated=bool(trunc[i]), success=win)
                        done[i] = True
                if done.all():
                    break
            for i in np.flatnonzero(~done):
                records[i]["truncated"] = True

    summary = strict_completion_summary(records)
    collapse = action_collapse_metrics(counts, len(table))
    return {
        "success_rate": float(summary["completion_rate"]),
        "timeout_survival_rate": float(summary["timeout_survival_rate"]),
        "death_rate": float(summary["death_rate"]),
        "mean_return": float(summary["mean_return"]),
        "mean_length": float(summary["mean_length"]),
        "closest_goal_m_best": float(closest.min()),
        "closest_goal_m_mean": float(closest.mean()),
        "action_collapse": collapse,
    }


def train_btr_single_seed(
    level: Path,
    variant: str,
    seed: int,
    *,
    budget_controls: int,
    num_envs: int = 64,
    repeat: int = 2,
    preset: str = "compact21",
    hidden: int = 256,
    batch_size: int = 256,
    lr: float = 1.5e-4,
    gamma: float = 0.995,
    n_step: int = 3,
    target_interval: int = 250,
    update_every_steps: int = 2,
    eval_episodes: int = 32,
    work_dir: Path,
    on_card: bool = False,
) -> dict[str, object]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    table = action_table(preset)
    first_np = table[:, :5]
    held_np = first_np.copy()
    held_np[:, [2, 4]] = 0.0

    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"btr_seed_{seed}", idle_steps=300
    )
    obs_dim = sun.FEATURE_DIM
    cfg = ValueConfig(
        hidden=hidden,
        quantiles=8,
        cosines=64,
        gamma=gamma,
        lr=lr,
        batch_size=batch_size,
        target_interval=target_interval,
        munchausen=True,
        spectral=True,
        noisy=True,
    )
    capacity = min(262144, max(32768, budget_controls // 2))
    if on_card:
        # As many updates per decision as the reference, launched together after each step.
        together = max(1, round(num_envs / (64 * update_every_steps)))
        update_every_steps = max(1, round(64 * update_every_steps / num_envs))
        agent = TensorValueAgent((obs_dim,), len(table), cfg, device=device, updates_per_call=together)
        replay = TensorReplay(capacity, (obs_dim,), alpha=0.2, device=device)
        nstep = TensorNStep(num_envs, (obs_dim,), n=n_step, gamma=gamma, device=device)
    else:
        agent = ValueAgent((obs_dim,), len(table), cfg, device=device)
        replay = Replay(capacity=capacity, shape=(obs_dim,), alpha=0.2)
        nstep = NStep(num_envs, n=n_step, gamma=gamma)

    total_decisions = budget_controls // repeat
    n_steps = max(1, total_decisions // num_envs)
    actual_controls = n_steps * num_envs * repeat

    obs_sum = np.zeros(obs_dim, dtype=np.float64)
    obs_sq = np.zeros(obs_dim, dtype=np.float64)
    obs_n = 0
    train_wins = 0
    train_episodes = 0
    closest_train = float("inf")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with BatchEnv(derived, variant=chosen_var, num_envs=num_envs, seed=seed) as env:
        env.reset(seed)
        feat = sun.Featurizer(num_envs, max_steps)
        obs = feat(env)
        best_dist = np.linalg.norm(env.observations[:, :3] * 50.0 - goal_np, axis=1)
        prev_health = np.rint(env.observations[:, 13] * 8.0)

        for step in range(n_steps):
            obs_sum += obs.sum(axis=0)
            obs_sq += np.square(obs).sum(axis=0)
            obs_n += num_envs
            mean = (obs_sum / max(obs_n, 1)).astype(np.float32)
            std = np.sqrt(np.maximum(obs_sq / max(obs_n, 1) - mean**2, 1e-4)).astype(np.float32)
            norm_obs = np.clip((obs - mean) / std, -10.0, 10.0).astype(np.float32)

            if step * num_envs < 2048:
                acts = rng.integers(0, len(table), size=num_envs)
            else:
                acts = agent.act(norm_obs, deterministic=False)

            nxt_raw, reward, term, trunc, _ = env.step_repeat(first_np[acts], held_np[acts], repeat)
            ended = term | trunc
            pos = nxt_raw[:, :3] * 50.0
            dist = np.linalg.norm(pos - goal_np, axis=1)
            grounded = (~ended) & (nxt_raw[:, 12] > 0.5)
            gain = np.where(grounded, np.clip(best_dist - dist, 0.0, 4.0), 0.0)
            cur_health = np.rint(nxt_raw[:, 13] * 8.0)
            damage = (~ended) & (cur_health < prev_health)

            win_mask = np.zeros(num_envs, dtype=bool)
            for idx in np.flatnonzero(term & ~trunc):
                win_mask[idx] = bool(env.state(int(idx)).get("success", False))

            # Match Orbit's Progress.step reward contract identically
            shaped = (
                reward
                + 3.0 * (term & ~win_mask)
                - (trunc & ~term & ~win_mask).astype(np.float32)
                + 0.1 * gain
                - damage.astype(np.float32)
            )
            landed = np.where(grounded, np.minimum(best_dist, dist), best_dist)
            closest_train = min(closest_train, float(landed.min()))
            train_wins += int(win_mask.sum())
            train_episodes += int(ended.sum())

            nxt_obs = feat(env)
            norm_nxt = np.clip((nxt_obs - mean) / std, -10.0, 10.0).astype(np.float32)
            if on_card:
                replay.add(*nstep.append(*(torch.as_tensor(x, device=device) for x in (
                    norm_obs, np.asarray(acts, np.int64), shaped.astype(np.float32), norm_nxt, term, trunc))))
            else:
                batch_tr = nstep.append_batch(norm_obs, acts, shaped, norm_nxt, term, trunc)
                if batch_tr is not None:
                    replay.add_batch(*batch_tr)

            if ended.any():
                env.reset_done(ended, seed=seed + step * num_envs + 99)
                nxt_obs = feat(env)
                reset_dist = np.linalg.norm(env.observations[:, :3] * 50.0 - goal_np, axis=1)
                best_dist = np.where(ended, reset_dist, landed)
                prev_health = np.rint(env.observations[:, 13] * 8.0)
            else:
                best_dist = landed
                prev_health = cur_health
            obs = nxt_obs

            if replay.size >= max(batch_size * 4, 2048) and step % update_every_steps == 0:
                beta = 0.4 + 0.6 * (step / max(n_steps - 1, 1))
                if on_card:
                    report = agent.learn(replay, beta=float(beta))
                    if step % 64 == 0:
                        agent.check(report)
                else:
                    agent.update(replay, rng, beta=float(beta))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    mean = (obs_sum / max(obs_n, 1)).astype(np.float32)
    std = np.sqrt(np.maximum(obs_sq / max(obs_n, 1) - mean**2, 1e-4)).astype(np.float32)
    unseen_seed = seed + 1000
    max_decisions = max(250, min(1400, max_steps // repeat + 100))

    det_eval = evaluate_btr_strict(
        agent, level, chosen_var, goal_np, preset=preset, obs_mean=mean, obs_std=std,
        episodes=eval_episodes, eval_seed=unseen_seed, deterministic=True, repeat=repeat,
        max_decisions=max_decisions, max_steps=max_steps,
    )
    stoch_eval = evaluate_btr_strict(
        agent, level, chosen_var, goal_np, preset=preset, obs_mean=mean, obs_std=std,
        episodes=eval_episodes, eval_seed=unseen_seed, deterministic=False, repeat=repeat,
        max_decisions=max_decisions, max_steps=max_steps,
    )

    return {
        "arm": f"{'btr_card' if on_card else 'btr'}:{preset}",
        "family": "off_policy_btr",
        "seed": seed,
        "unseen_eval_seed": unseen_seed,
        "controls": actual_controls,
        "decisions": actual_controls // repeat,
        "gradient_updates": int(agent.updates),
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(actual_controls / max(elapsed_s, 1e-6), 1),
        "train_episodes": train_episodes,
        "train_native_wins": train_wins,
        "closest_train_m": round(closest_train, 3),
        "deterministic_eval": det_eval,
        "stochastic_eval": stoch_eval,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "tutorial.json")
    p.add_argument("--variant", default="")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--budget-controls", type=int, default=1048576)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--card-envs", type=int, default=1024, help="environments of btr_card")
    p.add_argument("--arms", nargs="+", default=["ppo:compact21", "ppo:factorized", "btr:compact21"],
                   help="btr_card:compact21 is the BTR whose replay and updates stay on the card")
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "ppo_vs_btr_fair_20261216.json")
    args = p.parse_args(argv)

    repeat = 2
    ppo_envs = 256
    ppo_steps = 32
    ppo_updates = max(1, args.budget_controls // (ppo_envs * ppo_steps * repeat))
    exact_budget = ppo_updates * ppo_envs * ppo_steps * repeat

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "level": args.level.name,
        "variant": args.variant or json.loads(args.level.read_text(encoding="utf-8-sig")).get("default_variant", ""),
        "exact_budget_controls_per_seed": exact_budget,
        "seeds": list(args.seeds),
        "eval_episodes_per_mode": args.eval_episodes,
        "arms": {},
    }

    with tempfile.TemporaryDirectory(prefix="orbit_ppo_btr_") as tmp:
        tmp_dir = Path(tmp)
        for arm_name in args.arms:
            runs = []
            for s in args.seeds:
                print(f"[ppo-vs-btr] arm={arm_name} seed={s} budget={exact_budget:,} controls", flush=True)
                if arm_name.startswith("ppo:"):
                    spec = "flat:compact21" if arm_name == "ppo:compact21" else "factorized"
                    row = bas.train_single_run(
                        args.level, args.variant, spec, s,
                        num_envs=ppo_envs, steps=ppo_steps, updates=ppo_updates,
                        epochs=3, minibatch=2048, hidden=256, lr=3e-4, entropy_coef=0.01,
                        gamma=0.995, lam=0.95, clip=0.2, repeat=repeat, idle_steps=300,
                        eval_episodes=args.eval_episodes, work_dir=tmp_dir / arm_name.replace(":", "_"),
                    )
                    row["arm"] = arm_name
                    row["family"] = "on_policy_ppo"
                    row["gradient_updates"] = ppo_updates * 3 * ((ppo_envs * ppo_steps) // 2048)
                else:
                    row = train_btr_single_seed(
                        args.level, args.variant, s,
                        budget_controls=exact_budget,
                        num_envs=args.card_envs if arm_name.startswith("btr_card") else 64, repeat=repeat,
                        preset="compact21", hidden=256, batch_size=256, lr=1.5e-4,
                        gamma=0.995, n_step=3, target_interval=250, update_every_steps=2,
                        eval_episodes=args.eval_episodes, work_dir=tmp_dir,
                        on_card=arm_name.startswith("btr_card"),
                    )
                print(
                    f"  -> {row['controls_per_sec']:.0f} ctrl/s | grad_upd={row['gradient_updates']} | "
                    f"train_wins={row['train_native_wins']} | "
                    f"det={row['deterministic_eval']['success_rate']*100:.1f}% | "
                    f"stoch={row['stochastic_eval']['success_rate']*100:.1f}% | "
                    f"det_ret={row['deterministic_eval']['mean_return']:.2f}",
                    flush=True,
                )
                runs.append(row)

            dual = dual_eval_summary(
                [r["stochastic_eval"] for r in runs],
                [r["deterministic_eval"] for r in runs],
                seed=200,
            )
            report["arms"][arm_name] = {
                "family": runs[0]["family"],
                "controls_per_seed": exact_budget,
                "gradient_updates_mean": float(np.mean([r["gradient_updates"] for r in runs])),
                "wall_seconds_mean": round(float(np.mean([r["elapsed_s"] for r in runs])), 2),
                "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in runs])), 1),
                "train_native_wins_total": int(sum(r["train_native_wins"] for r in runs)),
                "closest_train_m_best": float(min(r["closest_train_m"] for r in runs)),
                "dual_eval": dual,
                "runs": runs,
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved fair PPO vs BTR report to {args.out}")


if __name__ == "__main__":
    main()
