"""Controlled multi-seed GPU PPO benchmark across action-space parameterizations.

Compares `flat:compact21`, `flat:platformer54`, `factorized` (MultiDiscrete [9,2,2,2]),
and `hierarchical` (7 macros x conditional 9 directions) under identical physical
budgets, `RunningStat` normalization, body-frame 20-ray lidar + clock features,
exact `terminated` vs `truncated` GAE bootstrapping, and strict native simulator
`success` evaluation (`stochastic` + `deterministic` on unseen seeds `seed + 1000`).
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

from mario_rl.action_heads import (
    ActionHeadPolicy,
    compute_gae_truncated,
    controls_to_held,
)
from mario_rl.cross_project_protocol import (
    action_collapse_metrics,
    bootstrap_ci,
    dual_eval_summary,
    interquartile_mean,
    strict_completion_summary,
)
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.rollout import Progress
import train_sunshine_secret_pure_rl as sun

DEFAULT_BENCHMARK_REWARD = {
    "goal_progress": {"mode": "best", "weight": 0.0001, "clamp": 2.0},
    "novelty": {
        "cell": 2.0,
        "vertical_cell": 2.0,
        "bonus": 0.02,
        "budget": 3.0,
        "grounded_only": True,
    },
    "idle_steps": 300,
}

DEFAULT_ARMS = (
    "flat:compact21",
    "flat:platformer54",
    "factorized",
    "hierarchical",
)


def parse_arm(spec: str) -> tuple[str, str]:
    if spec.startswith("flat:"):
        return "flat", spec.split(":", 1)[1]
    if spec in ("factorized", "hierarchical"):
        return spec, "compact21"
    raise ValueError(f"Unknown arm spec {spec!r}; use flat:<preset>, factorized, or hierarchical")


def prepare_pure_rl_level(
    source: Path, variant: str, work_dir: Path, *, idle_steps: int = 300
) -> tuple[Path, str, np.ndarray, int]:
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    chosen = variant or data.get("default_variant", "")
    reward_cfg = {**DEFAULT_BENCHMARK_REWARD, "idle_steps": int(idle_steps)}
    data.pop("reward", None)
    target_variant = None
    for entry in data.get("variants", []):
        entry.pop("reward", None)
        if entry.get("id") == chosen:
            entry["reward"] = reward_cfg
            target_variant = entry
    if target_variant is None:
        raise ValueError(f"Variant {chosen!r} not found in {source}")
    goal_id = target_variant.get("goal_star")
    star = next((c for c in data.get("collectibles", []) if c.get("id") == goal_id), None)
    if star is None:
        raise ValueError(f"Goal star {goal_id!r} not found for variant {chosen!r} in {source}")
    work_dir.mkdir(parents=True, exist_ok=True)
    derived = work_dir / f"{source.stem}_{chosen}_bench.json"
    derived.write_text(json.dumps(data), encoding="utf-8")
    max_steps = int(data.get("max_steps", 2400))
    return derived, chosen, np.asarray(star["position"], dtype=np.float32), max_steps


@torch.no_grad()
def evaluate_policy_native(
    policy: ActionHeadPolicy,
    level: Path,
    variant: str,
    goal_pos: np.ndarray,
    *,
    episodes: int,
    eval_seed: int,
    deterministic: bool,
    repeat: int = 2,
    max_decisions: int = 1200,
    max_steps: int = 2400,
) -> dict[str, object]:
    """Strict spawn evaluation on CPU `BatchEnv` using native simulator `success`."""
    device = next(policy.parameters()).device
    cpu_policy = ActionHeadPolicy(
        policy.obs_dim,
        policy.head_type,
        flat_preset=policy.flat_preset,
        hidden=policy.value_head.in_features,
        control_width=policy.control_width,
    ).to("cpu")
    cpu_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
    cpu_policy.eval()

    episode_records = [
        {"success": False, "terminated": False, "truncated": False, "return": 0.0, "length": 0}
        for _ in range(episodes)
    ]
    closest_m = np.full(episodes, np.inf, dtype=np.float64)
    done = np.zeros(episodes, dtype=bool)
    action_counts = np.zeros(policy.joint_cardinality, dtype=np.int64)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(eval_seed)
        with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
            env.reset(seed=eval_seed)
            feat = sun.Featurizer(episodes, max_steps)
            pos0 = env.observations[:, :3] * 50.0
            closest_m = np.minimum(closest_m, np.linalg.norm(pos0 - goal_pos, axis=1))
            for _ in range(max_decisions):
                obs_t = torch.from_numpy(feat(env))
                actions, _, _, first_ctrl = cpu_policy.act(obs_t, deterministic=deterministic)
                held_ctrl = controls_to_held(first_ctrl)
                joint_ids = cpu_policy.to_joint_index(actions).numpy()
                live = ~done
                for aid in joint_ids[live]:
                    action_counts[int(aid)] += 1

                _, reward, term, trunc, _ = env.step_repeat(
                    first_ctrl.numpy(), held_ctrl.numpy(), repeat
                )
                pos = env.observations[:, :3] * 50.0
                closest_m[live] = np.minimum(
                    closest_m[live], np.linalg.norm(pos[live] - goal_pos, axis=1)
                )
                for i in np.flatnonzero(live):
                    episode_records[i]["return"] += float(reward[i])
                    episode_records[i]["length"] += 1
                    if term[i] or trunc[i]:
                        native_win = bool(
                            term[i] and not trunc[i] and env.state(int(i)).get("success", False)
                        )
                        episode_records[i]["terminated"] = bool(term[i])
                        episode_records[i]["truncated"] = bool(trunc[i])
                        episode_records[i]["success"] = native_win
                        done[i] = True
                if done.all():
                    break
            for i in np.flatnonzero(~done):
                episode_records[i]["truncated"] = True

    summary = strict_completion_summary(episode_records)
    collapse = action_collapse_metrics(action_counts, policy.joint_cardinality)
    return {
        "success_rate": float(summary["completion_rate"]),
        "timeout_survival_rate": float(summary["timeout_survival_rate"]),
        "death_rate": float(summary["death_rate"]),
        "mean_return": float(summary["mean_return"]),
        "mean_length": float(summary["mean_length"]),
        "closest_goal_m_best": float(closest_m.min()),
        "closest_goal_m_mean": float(closest_m.mean()),
        "action_collapse": collapse,
    }


def train_single_run(
    level: Path,
    variant: str,
    arm: str,
    seed: int,
    *,
    num_envs: int,
    steps: int,
    updates: int,
    epochs: int,
    minibatch: int,
    hidden: int,
    lr: float,
    entropy_coef: float,
    gamma: float,
    lam: float,
    clip: float,
    repeat: int,
    idle_steps: int,
    eval_episodes: int,
    work_dir: Path,
) -> dict[str, object]:
    head_type, preset = parse_arm(arm)
    device = torch.device("cuda", 0)
    torch.manual_seed(seed)
    derived_path, chosen_variant, goal_np, max_steps = prepare_pure_rl_level(
        level, variant, work_dir / f"seed_{seed}", idle_steps=idle_steps
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)

    with GpuBatchEnv(derived_path, num_envs, chosen_variant, seed) as env:
        env.reset(seed)
        features = sun.Featurizer(num_envs, max_steps)
        rays = torch.empty((num_envs, len(sun.RAYS)), dtype=torch.float32, device=device)
        policy = ActionHeadPolicy(
            sun.FEATURE_DIM,
            head_type=head_type,
            flat_preset=preset,
            hidden=hidden,
            control_width=5,
        ).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

        act_shape = (
            (steps, num_envs)
            if head_type == "flat"
            else ((steps, num_envs, 4) if head_type == "factorized" else (steps, num_envs, 2))
        )
        obs_buf = torch.empty((steps, num_envs, sun.FEATURE_DIM), dtype=torch.float32, device=device)
        act_buf = torch.empty(act_shape, dtype=torch.long, device=device)
        logp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        trunc_next_v = torch.zeros((steps, num_envs), dtype=torch.float32, device=device)
        rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
        term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
        trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
        win_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)

        progress = Progress(env.observations, goal_t, curriculum=False)
        trunc_next_v.zero_()
        total_train_wins = 0
        total_train_episodes = 0
        trunc_bootstraps = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        for update in range(1, updates + 1):
            trunc_next_v.zero_()
            with torch.no_grad():
                for step in range(steps):
                    env.sense_body(sun.RAYS, 12.0, out=rays)
                    x = features.from_tensors(env.observations, rays)
                    obs_buf[step].copy_(x)
                    act, logp, val, first_ctrl = policy.act(x, deterministic=False)
                    act_buf[step].copy_(act)
                    logp_buf[step].copy_(logp)
                    val_buf[step].copy_(val)
                    held_ctrl = controls_to_held(first_ctrl)
                    step_seed = seed + ((update - 1) * steps + step + 1) * num_envs
                    nxt, reward, term, trunc, success, reached = env.step_autoreset(
                        first_ctrl, held_ctrl, repeat, step_seed
                    )
                    shaped, ended, step_wins = progress.step(
                        nxt, reward, term, trunc, success, reached
                    )
                    rew_buf[step].copy_(shaped)
                    term_buf[step].copy_(term)
                    trunc_buf[step].copy_(trunc)
                    win_buf[step].copy_(step_wins)

                    pure_trunc = trunc & ~term
                    if pure_trunc.any():
                        idx_trunc = pure_trunc.nonzero(as_tuple=False).squeeze(-1)
                        trunc_x = features.from_tensors(reached[idx_trunc], rays[idx_trunc])
                        _, tv = policy.encode(trunc_x)
                        trunc_next_v[step, idx_trunc] = tv
                        trunc_bootstraps += int(idx_trunc.numel())

                env.sense_body(sun.RAYS, 12.0, out=rays)
                tail_x = features.from_tensors(env.observations, rays)
                _, tail_val = policy.encode(tail_x)
                raw_next = torch.cat((val_buf[1:], tail_val.unsqueeze(0)), dim=0)
                next_values = torch.where(trunc_buf & ~term_buf, trunc_next_v, raw_next)
                adv, returns = compute_gae_truncated(
                    rew_buf, val_buf, next_values, term_buf, trunc_buf, gamma=gamma, lam=lam
                )

            flat_obs = obs_buf.flatten(0, 1)
            flat_act = act_buf.flatten(0, 1)
            flat_old_logp = logp_buf.flatten(0, 1)
            flat_adv = adv.flatten(0, 1)
            flat_ret = returns.flatten(0, 1)
            n_samples = flat_obs.shape[0]

            for _ in range(epochs):
                perm = torch.randperm(n_samples, device=device)
                for mb in perm.split(min(minibatch, n_samples)):
                    new_logp, ent, new_val = policy.evaluate_actions(flat_obs[mb], flat_act[mb])
                    mb_adv = flat_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                    ratio = (new_logp - flat_old_logp[mb]).exp()
                    pg1 = ratio * mb_adv
                    pg2 = ratio.clamp(1.0 - clip, 1.0 + clip) * mb_adv
                    policy_loss = -torch.minimum(pg1, pg2).mean()
                    value_loss = 0.25 * F.mse_loss(new_val, flat_ret[mb])
                    loss = policy_loss + value_loss - entropy_coef * ent.mean()

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

            policy.update_obs_stats(flat_obs)
            total_train_episodes += int((term_buf | trunc_buf).sum().item())
            total_train_wins += int(win_buf.sum().item())

        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

    total_controls = updates * steps * num_envs * repeat
    total_decisions = updates * steps * num_envs
    train_diag = policy.action_diagnostics(act_buf.flatten(0, 1))
    unseen_seed = seed + 1000
    max_decisions = max(250, min(1400, max_steps // repeat + 100))

    stoch_eval = evaluate_policy_native(
        policy,
        level,
        chosen_variant,
        goal_np,
        episodes=eval_episodes,
        eval_seed=unseen_seed,
        deterministic=False,
        repeat=repeat,
        max_decisions=max_decisions,
        max_steps=max_steps,
    )
    det_eval = evaluate_policy_native(
        policy,
        level,
        chosen_variant,
        goal_np,
        episodes=eval_episodes,
        eval_seed=unseen_seed,
        deterministic=True,
        repeat=repeat,
        max_decisions=max_decisions,
        max_steps=max_steps,
    )

    return {
        "arm": arm,
        "head_type": head_type,
        "seed": seed,
        "unseen_eval_seed": unseen_seed,
        "total_logits": policy.total_logits,
        "joint_cardinality": policy.joint_cardinality,
        "decisions": total_decisions,
        "controls": total_controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(total_controls / max(elapsed_s, 1e-6), 1),
        "decisions_per_sec": round(total_decisions / max(elapsed_s, 1e-6), 1),
        "train_episodes": total_train_episodes,
        "train_native_wins": total_train_wins,
        "closest_train_m": round(float(progress.closest.min().item()), 3),
        "trunc_bootstraps": trunc_bootstraps,
        "train_action_diagnostics": train_diag,
        "stochastic_eval": stoch_eval,
        "deterministic_eval": det_eval,
    }


def run_benchmark(args) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for benchmark_action_spaces.py")
    results: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "budget_per_seed": {
            "num_envs": args.num_envs,
            "steps": args.steps,
            "updates": args.updates,
            "repeat": args.repeat,
            "decisions": args.num_envs * args.steps * args.updates,
            "controls": args.num_envs * args.steps * args.updates * args.repeat,
        },
        "seeds": list(args.seeds),
        "arms": list(args.arms),
        "eval_episodes_per_mode": args.eval_episodes,
        "levels": [],
    }

    with tempfile.TemporaryDirectory(prefix="orbit_action_bench_") as tmp:
        tmp_dir = Path(tmp)
        for level_spec in args.levels:
            if "::" in level_spec:
                lpath_str, lvar = level_spec.split("::", 1)
            else:
                lpath_str, lvar = level_spec, ""
            lpath = Path(lpath_str).resolve()
            data = json.loads(lpath.read_text(encoding="utf-8-sig"))
            chosen_var = lvar or data.get("default_variant", "")
            is_retail_local = "original" in lpath.stem.lower()
            arm_summaries = {}
            for arm in args.arms:
                seed_runs = []
                for seed in args.seeds:
                    print(
                        f"[action-bench] level={lpath.name} ({chosen_var}) arm={arm} seed={seed}",
                        flush=True,
                    )
                    row = train_single_run(
                        lpath,
                        chosen_var,
                        arm,
                        seed,
                        num_envs=args.num_envs,
                        steps=args.steps,
                        updates=args.updates,
                        epochs=args.epochs,
                        minibatch=args.minibatch,
                        hidden=args.hidden,
                        lr=args.lr,
                        entropy_coef=args.entropy,
                        gamma=args.gamma,
                        lam=args.lam,
                        clip=args.clip,
                        repeat=args.repeat,
                        idle_steps=args.idle_steps,
                        eval_episodes=args.eval_episodes,
                        work_dir=tmp_dir / lpath.stem / arm.replace(":", "_"),
                    )
                    print(
                        f"  -> sps={row['controls_per_sec']:.0f} ctrl/s | "
                        f"train_wins={row['train_native_wins']} | "
                        f"det_succ={row['deterministic_eval']['success_rate']*100:.1f}% | "
                        f"stoch_succ={row['stochastic_eval']['success_rate']*100:.1f}% | "
                        f"best_m={row['deterministic_eval']['closest_goal_m_best']:.2f}",
                        flush=True,
                    )
                    seed_runs.append(row)

                dual = dual_eval_summary(
                    [r["stochastic_eval"] for r in seed_runs],
                    [r["deterministic_eval"] for r in seed_runs],
                    seed=100,
                )
                arm_summaries[arm] = {
                    "total_logits": seed_runs[0]["total_logits"],
                    "joint_cardinality": seed_runs[0]["joint_cardinality"],
                    "controls_per_sec_mean": float(
                        np.mean([r["controls_per_sec"] for r in seed_runs])
                    ),
                    "train_native_wins_total": int(sum(r["train_native_wins"] for r in seed_runs)),
                    "closest_train_m_best": float(min(r["closest_train_m"] for r in seed_runs)),
                    "dual_eval": dual,
                    "mean_det_norm_entropy": float(
                        np.mean(
                            [r["deterministic_eval"]["action_collapse"]["normalized_entropy"] for r in seed_runs]
                        )
                    ),
                    "collapsed_seeds_det": int(
                        sum(
                            1
                            for r in seed_runs
                            if r["deterministic_eval"]["action_collapse"]["collapsed"]
                        )
                    ),
                    "runs": seed_runs,
                }
            results["levels"].append(
                {
                    "level_name": lpath.name,
                    "variant": chosen_var,
                    "retail_local_only": is_retail_local,
                    "arms": arm_summaries,
                }
            )
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--levels",
        nargs="+",
        default=[
            str(ROOT / "levels" / "tutorial.json"),
            str(ROOT / "levels" / "twisty_trials.json"),
        ],
        help="Level paths (optionally path::variant)",
    )
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--idle-steps", type=int, default=300)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "benchmarks" / "action_space_gpu_20261216.json",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = run_benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
