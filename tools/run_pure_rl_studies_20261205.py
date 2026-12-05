"""Run three controlled pure-RL studies and record all seeds/checkpoints transparently.

1. Study A (benchmarks/lidar_ablation_20261205.json):
   Paired 3-seed PPO vector vs lidar ablation on sms_rico_ex0_original (main),
   262,144 transitions/run, frozen evaluation from full spawn across {greedy, sampled}
   x {0%, 10% action noise}.

2. Study B (benchmarks/anchor_curriculum_eval_20261205.json):
   Controlled 3-seed evaluation of mario_rl.curriculum.AnchorCurriculum vs spawn-only
   PPO on tutorial.json (main) using its authored geometric spawn waypoints,
   131,072 transitions/run, evaluated strictly from full spawn across {greedy, sampled}
   x {0%, 10% action noise}.

3. Study C (benchmarks/pixel_ppo_visual_rand_20261205.json):
   Paired 3-seed pure-vision PPO (nominal vs --visual-randomization) on
   sms_rico_ex0_original (main), 131,072 transitions/run, evaluated strictly from
   full spawn across {nominal, randomized} x {greedy, sampled}.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))

from mario_rl import BatchEnv
from mario_rl.curriculum import AnchorCurriculum, add_anchor_variants
from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
from mario_rl.terminal import native_successes
from mario_rl.wrappers import action_table
import train_learner_comparison as tlc

STUDY_ROOT = ROOT / "runs/studies_20261205"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_tlc(args_list):
    cmd = [sys.executable, str(ROOT / "examples/train_learner_comparison.py"), *args_list]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def study_a_lidar_ablation():
    print("=== Study A: Controlled --obs lidar vs vector ablation ===", flush=True)
    base_dir = STUDY_ROOT / "lidar"
    base_dir.mkdir(parents=True, exist_ok=True)

    level = ROOT / "levels/sms_rico_ex0_original.json"
    variant = "main"
    seeds = [0, 1, 2]
    budget = 262_144
    num_envs = 32

    runs = []
    grid = []
    for obs_mode in ("vector", "lidar"):
        for seed in seeds:
            run_dir = base_dir / f"ppo_{obs_mode}_seed{seed}"
            summary_path = run_dir / "training_summary.json"
            ckpt = run_dir / "checkpoint.pt"
            if summary_path.is_file() and ckpt.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                wall = float(summary.get("seconds", 0.0))
            else:
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                t0 = time.perf_counter()
                run_tlc([
                    "--algorithm", "ppo",
                    "--obs", obs_mode,
                    "--actions", "compact21",
                    "--level", str(level),
                    "--variant", variant,
                    "--run-dir", str(run_dir),
                    "--transitions", str(budget),
                    "--num-envs", str(num_envs),
                    "--ppo-rollout", "128",
                    "--batch-size", "256",
                    "--hidden", "256",
                    "--start-fraction", "0.0",
                    "--seed", str(seed),
                    "--device", "cuda",
                    "--eval-episodes", "0",
                    "--log-every", "65536",
                ])
                wall = time.perf_counter() - t0
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            runs.append({
                "obs": obs_mode,
                "seed": seed,
                "transitions": summary["transitions"],
                "wall_seconds": round(wall, 2),
                "train_full_start_episodes": summary["full_start_episodes"],
                "train_full_start_successes": summary["full_start_successes"],
                "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
                "checkpoint_sha256": sha256_file(ckpt),
            })
            print(
                f"  [A] obs={obs_mode:6s} seed={seed}: {wall:.1f}s, "
                f"train_succ={summary['full_start_successes']}/{summary['full_start_episodes']}",
                flush=True,
            )
            for sample in (False, True):
                for noise in (0.0, 0.10):
                    ev = tlc.evaluate(
                        ckpt,
                        episodes=16,
                        cap=3000,
                        device="cuda",
                        seed=seed + 1000,
                        sample=sample,
                        action_noise=noise,
                    )
                    row = {
                        "obs": obs_mode,
                        "seed": seed,
                        "policy_mode": "sampled" if sample else "greedy",
                        "action_noise": noise,
                        "successes": ev["successes"],
                        "episodes": ev["episodes"],
                        "success_rate": ev["success_rate"],
                        "mean_steps": round(ev["mean_steps"], 2),
                        "externally_capped": ev["externally_capped"],
                        "changed_action_labels": ev["changed_action_labels"],
                    }
                    grid.append(row)
                    print(
                        f"      eval mode={row['policy_mode']:7s} noise={noise:.2f}: "
                        f"{row['successes']:2d}/{row['episodes']} mean_steps={row['mean_steps']}",
                        flush=True,
                    )

    agg = {}
    for obs_mode in ("vector", "lidar"):
        for mode in ("greedy", "sampled"):
            for noise in (0.0, 0.10):
                subset = [r for r in grid if r["obs"] == obs_mode and r["policy_mode"] == mode and r["action_noise"] == noise]
                key = f"{obs_mode}_{mode}_noise{int(noise*100)}"
                agg[key] = {
                    "successes": sum(r["successes"] for r in subset),
                    "episodes": sum(r["episodes"] for r in subset),
                    "per_seed_successes": [r["successes"] for r in subset],
                }

    report = {
        "date": "2026-12-05",
        "study": "controlled_lidar_vs_vector_ppo_ablation",
        "pure_rl": True,
        "demonstrations": False,
        "start_fraction": 0.0,
        "level": "levels/sms_rico_ex0_original.json",
        "variant": variant,
        "level_sha256": sha256_file(level),
        "budget_transitions_per_run": budget,
        "seeds": seeds,
        "device": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "runs": runs,
        "evaluation_grid": grid,
        "aggregates": agg,
    }
    out = ROOT / "benchmarks/lidar_ablation_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}", flush=True)
    return report


def _train_curriculum_or_spawn(
    *,
    use_curriculum: bool,
    seed: int,
    budget: int,
    out_ckpt: Path,
    curriculum_level: Path,
    anchors: list[str],
    base_variant: str,
):
    """Train PolicyAgent (PPO) with either AnchorCurriculum or spawn-only on tutorial.json."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    table = action_table("compact21")
    num_envs = 16
    rollout = 128

    if use_curriculum:
        curriculum = AnchorCurriculum(
            anchors,
            base_variant,
            threshold=0.65,
            window=32,
            min_episodes=16,
            base_share=0.25,
            seed=seed,
        )
        all_variants = list(dict.fromkeys([*anchors, base_variant]))
        pools = {v: BatchEnv(curriculum_level, variant=v, num_envs=num_envs, seed=seed + idx * 17) for idx, v in enumerate(all_variants)}
        for p in pools.values():
            p.reset(seed=seed)
        active_variants = [curriculum.sample() for _ in range(num_envs)]
    else:
        curriculum = None
        pools = {base_variant: BatchEnv(curriculum_level, variant=base_variant, num_envs=num_envs, seed=seed)}
        pools[base_variant].reset(seed=seed)
        active_variants = [base_variant] * num_envs

    obs_dim = pools[base_variant].obs_dim
    cfg = PolicyConfig(hidden=256, gamma=0.995, rollout=rollout, minibatch=256)
    agent = PolicyAgent((obs_dim,), len(table), cfg, str(device))

    def read_obs():
        return np.stack([pools[v].observations[i] for i, v in enumerate(active_variants)], axis=0).astype(np.float32)

    obs = read_obs()
    transitions = 0
    episodes = 0
    full_spawn_episodes = 0
    full_spawn_successes = 0
    unlock_history = []
    t0 = time.perf_counter()

    try:
        while transitions < budget:
            actions = agent.act(obs)
            next_obs = np.empty_like(obs)
            rewards = np.zeros(num_envs, dtype=np.float32)
            terms = np.zeros(num_envs, dtype=bool)
            truncs = np.zeros(num_envs, dtype=bool)

            # Group active envs by variant to step vectorized pools cleanly
            by_var = {}
            for i, v in enumerate(active_variants):
                by_var.setdefault(v, []).append(i)

            for v, idxs in by_var.items():
                pool = pools[v]
                # All slots share the pool; step full pool with chosen actions for active slots, idle for others
                act_mat = np.zeros((num_envs, table.shape[1]), dtype=np.float32)
                for i in idxs:
                    act_mat[i] = table[actions[i]]
                _, rew, tm, tr, _ = pool.step(act_mat)
                done_v = tm | tr
                succ_v = native_successes(pool, done_v)
                for i in idxs:
                    next_obs[i] = pool.observations[i]
                    rewards[i] = rew[i]
                    terms[i] = bool(tm[i])
                    truncs[i] = bool(tr[i])
                    if done_v[i]:
                        episodes += 1
                        s_i = bool(succ_v[i])
                        if v == base_variant:
                            full_spawn_episodes += 1
                            full_spawn_successes += int(s_i)
                        if curriculum is not None:
                            unlocked = curriculum.record(v, s_i)
                            if unlocked:
                                unlock_history.append({"transitions": transitions + num_envs, "frontier": curriculum.frontier})
                if done_v.any():
                    pool.reset_done(done_v, seed=int(rng.integers(0, 2**31)))
                for i in idxs:
                    if done_v[i] and curriculum is not None:
                        active_variants[i] = curriculum.sample()

            agent.observe(obs, actions, rewards, next_obs, terms, truncs)
            agent.update(rng)
            obs = read_obs()
            transitions += num_envs
        agent.update(rng, force=True)
    finally:
        for p in pools.values():
            p.close()

    wall = time.perf_counter() - t0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "agent": agent.checkpoint(),
        "obs_dim": obs_dim,
        "actions": len(table),
        "use_curriculum": use_curriculum,
        "seed": seed,
        "transitions": transitions,
    }, out_ckpt)
    return {
        "mode": "anchor_curriculum" if use_curriculum else "spawn_only",
        "seed": seed,
        "transitions": transitions,
        "wall_seconds": round(wall, 2),
        "episodes": episodes,
        "train_full_spawn_episodes": full_spawn_episodes,
        "train_full_spawn_successes": full_spawn_successes,
        "final_frontier": curriculum.frontier if curriculum is not None else None,
        "curriculum_complete": curriculum.complete if curriculum is not None else None,
        "unlock_history": unlock_history,
        "checkpoint": str(out_ckpt.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(out_ckpt),
    }


def _eval_tutorial_spawn(ckpt: Path, level: Path, variant: str, *, seed: int, sample: bool, action_noise: float, episodes: int = 16, cap: int = 1200):
    saved = torch.load(ckpt, map_location="cuda", weights_only=True)
    data = saved["agent"]
    agent = PolicyAgent((saved["obs_dim"],), saved["actions"], PolicyConfig(**data["config"]), "cuda")
    agent.model.load_state_dict(data["model"])
    table = action_table("compact21")
    rng = np.random.default_rng(seed + 4242)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        done = np.zeros(episodes, dtype=bool)
        success = np.zeros(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=int)
        deaths = np.zeros(episodes, dtype=int)
        returns = np.zeros(episodes, dtype=np.float64)
        for _ in range(cap):
            obs = env.observations.copy()
            acts = agent.act(obs, deterministic=not sample)
            if action_noise > 0:
                mask = rng.random(episodes) < action_noise
                acts[mask] = rng.integers(len(table), size=int(mask.sum()))
            _, rew, tm, tr, _ = env.step(table[acts])
            live = ~done
            steps[live] += 1
            returns[live] += rew[live]
            newly = live & (tm | tr)
            if newly.any():
                succ = native_successes(env, newly)
                success |= succ
                for i in np.flatnonzero(newly):
                    deaths[i] = int(env.state(int(i)).get("deaths", 0))
            done |= newly
            if done.all():
                break
    return {
        "successes": int(success.sum()),
        "episodes": episodes,
        "success_rate": float(success.mean()),
        "deaths": int(deaths.sum()),
        "mean_steps": round(float(steps.mean()), 2),
        "mean_return": round(float(returns.mean()), 3),
    }


def study_b_anchor_curriculum():
    print("=== Study B: Controlled AnchorCurriculum vs Spawn-Only PPO ===", flush=True)
    base_dir = STUDY_ROOT / "curriculum"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    source_level = ROOT / "levels/tutorial.json"
    curr_level = base_dir / "tutorial_with_anchors.json"
    anchors = add_anchor_variants(source_level, curr_level, base_variant="main", every=1)
    seeds = [0, 1, 2]
    budget = 131_072

    runs = []
    grid = []
    for use_curr in (False, True):
        label = "anchor_curriculum" if use_curr else "spawn_only"
        for seed in seeds:
            ckpt = base_dir / f"{label}_seed{seed}.pt"
            run_row = _train_curriculum_or_spawn(
                use_curriculum=use_curr,
                seed=seed,
                budget=budget,
                out_ckpt=ckpt,
                curriculum_level=curr_level,
                anchors=anchors,
                base_variant="main",
            )
            runs.append(run_row)
            print(
                f"  [B] mode={label:17s} seed={seed}: {run_row['wall_seconds']:.1f}s "
                f"frontier={run_row['final_frontier']} train_spawn_succ={run_row['train_full_spawn_successes']}/{run_row['train_full_spawn_episodes']}",
                flush=True,
            )
            for sample in (False, True):
                for noise in (0.0, 0.10):
                    ev = _eval_tutorial_spawn(ckpt, source_level, "main", seed=seed + 2000, sample=sample, action_noise=noise)
                    row = {
                        "mode": label,
                        "seed": seed,
                        "policy_mode": "sampled" if sample else "greedy",
                        "action_noise": noise,
                        **ev,
                    }
                    grid.append(row)
                    print(
                        f"      eval_from_spawn mode={row['policy_mode']:7s} noise={noise:.2f}: "
                        f"{row['successes']:2d}/{row['episodes']} deaths={row['deaths']}",
                        flush=True,
                    )

    agg = {}
    for label in ("spawn_only", "anchor_curriculum"):
        for mode in ("greedy", "sampled"):
            for noise in (0.0, 0.10):
                subset = [r for r in grid if r["mode"] == label and r["policy_mode"] == mode and r["action_noise"] == noise]
                key = f"{label}_{mode}_noise{int(noise*100)}"
                agg[key] = {
                    "successes": sum(r["successes"] for r in subset),
                    "episodes": sum(r["episodes"] for r in subset),
                    "per_seed_successes": [r["successes"] for r in subset],
                    "total_deaths": sum(r["deaths"] for r in subset),
                }

    report = {
        "date": "2026-12-05",
        "study": "controlled_anchor_curriculum_evaluation",
        "level": "levels/tutorial.json",
        "variant": "main",
        "anchors": anchors,
        "note": "tutorial.json contains 2 authored geometric spawn waypoints (not human playthrough demonstrations). All evaluations start strictly from full spawn on unmodified levels/tutorial.json.",
        "budget_transitions_per_run": budget,
        "seeds": seeds,
        "device": torch.cuda.get_device_name(0),
        "runs": runs,
        "evaluation_grid": grid,
        "aggregates": agg,
    }
    out = ROOT / "benchmarks/anchor_curriculum_eval_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}", flush=True)
    return report


def study_c_pixel_visual_randomization():
    print("=== Study C: Multi-seed Pure-Vision Pixel PPO + Visual Randomization ===", flush=True)
    base_dir = STUDY_ROOT / "pixels"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    level = ROOT / "levels/sms_rico_ex0_original.json"
    variant = "main"
    seeds = [0, 1, 2]
    budget = 131_072
    num_envs = 32

    runs = []
    grid = []
    for visual_rand in (False, True):
        tag = "visual_rand" if visual_rand else "nominal"
        for seed in seeds:
            run_dir = base_dir / f"ppo_pixels_{tag}_seed{seed}"
            args_list = [
                "--algorithm", "ppo",
                "--obs", "pixels",
                "--actions", "compact21",
                "--level", str(level),
                "--variant", variant,
                "--run-dir", str(run_dir),
                "--transitions", str(budget),
                "--num-envs", str(num_envs),
                "--size", "64",
                "--stack", "4",
                "--ppo-rollout", "64",
                "--batch-size", "128",
                "--hidden", "256",
                "--start-fraction", "0.0",
                "--seed", str(seed),
                "--device", "cuda",
                "--eval-episodes", "0",
                "--log-every", "32768",
            ]
            if visual_rand:
                args_list.append("--visual-randomization")
            t0 = time.perf_counter()
            run_tlc(args_list)
            wall = time.perf_counter() - t0
            summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
            ckpt = run_dir / "checkpoint.pt"
            runs.append({
                "train_visual_randomization": visual_rand,
                "seed": seed,
                "transitions": summary["transitions"],
                "wall_seconds": round(wall, 2),
                "train_full_start_episodes": summary["full_start_episodes"],
                "train_full_start_successes": summary["full_start_successes"],
                "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
                "checkpoint_sha256": sha256_file(ckpt),
            })
            print(
                f"  [C] pixels {tag:11s} seed={seed}: {wall:.1f}s, "
                f"train_succ={summary['full_start_successes']}/{summary['full_start_episodes']}",
                flush=True,
            )
            for eval_rand in (False, True):
                for sample in (False, True):
                    ev = tlc.evaluate(
                        ckpt,
                        episodes=16,
                        cap=3000,
                        device="cuda",
                        seed=seed + 3000,
                        sample=sample,
                        randomize=eval_rand,
                    )
                    row = {
                        "train_condition": tag,
                        "seed": seed,
                        "eval_condition": "randomized" if eval_rand else "nominal",
                        "policy_mode": "sampled" if sample else "greedy",
                        "successes": ev["successes"],
                        "episodes": ev["episodes"],
                        "success_rate": ev["success_rate"],
                        "mean_steps": round(ev["mean_steps"], 2),
                        "externally_capped": ev["externally_capped"],
                    }
                    grid.append(row)
                    print(
                        f"      eval={row['eval_condition']:10s} mode={row['policy_mode']:7s}: "
                        f"{row['successes']:2d}/{row['episodes']} mean_steps={row['mean_steps']}",
                        flush=True,
                    )

    agg = {}
    for tag in ("nominal", "visual_rand"):
        for ev_cond in ("nominal", "randomized"):
            for mode in ("greedy", "sampled"):
                subset = [r for r in grid if r["train_condition"] == tag and r["eval_condition"] == ev_cond and r["policy_mode"] == mode]
                key = f"train_{tag}__eval_{ev_cond}__{mode}"
                agg[key] = {
                    "successes": sum(r["successes"] for r in subset),
                    "episodes": sum(r["episodes"] for r in subset),
                    "per_seed_successes": [r["successes"] for r in subset],
                }

    report = {
        "date": "2026-12-05",
        "study": "controlled_pure_vision_pixel_ppo_and_visual_randomization",
        "pure_rl": True,
        "demonstrations": False,
        "start_fraction": 0.0,
        "level": "levels/sms_rico_ex0_original.json",
        "variant": variant,
        "level_sha256": sha256_file(level),
        "budget_transitions_per_run": budget,
        "seeds": seeds,
        "device": torch.cuda.get_device_name(0),
        "runs": runs,
        "evaluation_grid": grid,
        "aggregates": agg,
    }
    out = ROOT / "benchmarks/pixel_ppo_visual_rand_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}", flush=True)
    return report


def main():
    study_a_lidar_ablation()
    study_b_anchor_curriculum()
    study_c_pixel_visual_randomization()
    print("=== ALL THREE PURE-RL STUDIES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
