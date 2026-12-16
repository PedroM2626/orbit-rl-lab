"""Multi-Agent Reinforcement Learning (MARL) trainer and Elo tournament runner.

Trains `IPPO`, `MAPPO` (CTDE), and `CommMAPPO` (CTDE + permutation-invariant mean-field
communication) across Orbit's four MARL modes (`race`, `coin_hoard`, `tag`, `coop_switch`),
and optionally runs a full matched-budget comparison + head-to-head round-robin tournament.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from mario_rl.action_heads import compute_gae_truncated
from mario_rl.cross_project_protocol import bootstrap_ci, interquartile_mean
from mario_rl.marl import (
    MarlBatchEnv,
    MarlConfig,
    evaluate_marl_tournament,
    extract_reverse_curriculum_spawns,
    make_marl_policy,
)


def _ppo_update_slice(
    policy,
    optimizer: torch.optim.Optimizer,
    flat_obs: torch.Tensor,
    flat_g: torch.Tensor,
    flat_act: torch.Tensor,
    flat_old_logp: torch.Tensor,
    flat_adv: torch.Tensor,
    flat_ret: torch.Tensor,
    *,
    agent_slice: slice | None,
    epochs: int,
    minibatch: int,
    clip: float,
    entropy_coef: float,
) -> float:
    """Update either all agents (parameter sharing) or a role subset (`tag` mode)."""
    # Shapes of inputs: obs [T, K, M, D], g [T, K, D_g], act/logp/adv/ret [T, K, M]
    t_steps, k_arenas, m_agents, _ = flat_obs.shape
    obs_tk = flat_obs.reshape(t_steps * k_arenas, m_agents, -1)
    g_tk = flat_g.reshape(t_steps * k_arenas, -1)
    act_tk = (
        flat_act.reshape(t_steps * k_arenas, m_agents, -1)
        if flat_act.ndim == 4
        else flat_act.reshape(t_steps * k_arenas, m_agents)
    )
    oldlp_tk = flat_old_logp.reshape(t_steps * k_arenas, m_agents)
    adv_tk = flat_adv.reshape(t_steps * k_arenas, m_agents)
    ret_tk = flat_ret.reshape(t_steps * k_arenas, m_agents)

    n = obs_tk.shape[0]
    bs = min(minibatch, n)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(n, device=obs_tk.device)
        for idx in perm.split(bs):
            new_lp, ent, new_v = policy.evaluate_actions(obs_tk[idx], g_tk[idx], act_tk[idx])
            sl = slice(None) if agent_slice is None else agent_slice
            lp_s = new_lp[:, sl].reshape(-1)
            old_s = oldlp_tk[idx][:, sl].reshape(-1)
            ent_s = ent[:, sl].reshape(-1)
            v_s = new_v[:, sl].reshape(-1)
            ret_s = ret_tk[idx][:, sl].reshape(-1)
            adv_s = adv_tk[idx][:, sl].reshape(-1)
            adv_s = (adv_s - adv_s.mean()) / (adv_s.std(unbiased=False) + 1e-8)

            ratio = (lp_s - old_s).exp()
            pg1 = ratio * adv_s
            pg2 = ratio.clamp(1.0 - clip, 1.0 + clip) * adv_s
            p_loss = -torch.minimum(pg1, pg2).mean()
            v_loss = 0.25 * F.mse_loss(v_s, ret_s)
            loss = p_loss + v_loss - entropy_coef * ent_s.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach().item()))
    return float(np.mean(losses)) if losses else 0.0


def train_marl_run(
    cfg: MarlConfig,
    algo: str,
    *,
    steps: int = 32,
    updates: int = 35,
    epochs: int = 3,
    minibatch: int = 256,
    hidden: int = 192,
    lr: float = 3e-4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    entropy_coef: float = 0.015,
    init_policies: dict | None = None,
) -> dict[str, object]:
    torch.manual_seed(cfg.seed)
    with MarlBatchEnv(cfg) as env:
        device = env.device
        k, m = env.k, env.m
        role_split = (cfg.mode == "tag")

        if role_split:
            if init_policies is not None:
                pursuer = init_policies["pursuer"].to(device)
                runner = init_policies["runner"].to(device)
            else:
                pursuer = make_marl_policy(
                    algo, env.local_obs_dim, env.global_state_dim, m, env.num_actions, hidden, action_head=cfg.action_head
                ).to(device)
                runner = make_marl_policy(
                    algo, env.local_obs_dim, env.global_state_dim, m, env.num_actions, hidden, action_head=cfg.action_head
                ).to(device)
            opt_p = torch.optim.Adam(pursuer.parameters(), lr=lr, eps=1e-5)
            opt_r = torch.optim.Adam(runner.parameters(), lr=lr, eps=1e-5)
            policies = {"pursuer": pursuer, "runner": runner}
        else:
            if init_policies is not None:
                shared = init_policies["shared"].to(device)
            else:
                shared = make_marl_policy(
                    algo, env.local_obs_dim, env.global_state_dim, m, env.num_actions, hidden, action_head=cfg.action_head
                ).to(device)
            opt_s = torch.optim.Adam(shared.parameters(), lr=lr, eps=1e-5)
            policies = {"shared": shared}

        obs_buf = torch.empty((steps, k, m, env.local_obs_dim), dtype=torch.float32, device=device)
        g_buf = torch.empty((steps, k, env.global_state_dim), dtype=torch.float32, device=device)
        act_shape = (steps, k, m, 4) if cfg.action_head == "factorized" else (steps, k, m)
        act_buf = torch.empty(act_shape, dtype=torch.long, device=device)
        logp_buf = torch.empty((steps, k, m), dtype=torch.float32, device=device)
        val_buf = torch.empty((steps, k, m), dtype=torch.float32, device=device)
        next_val_buf = torch.empty((steps, k, m), dtype=torch.float32, device=device)
        rew_buf = torch.empty((steps, k, m), dtype=torch.float32, device=device)
        term_buf = torch.empty((steps, k), dtype=torch.bool, device=device)
        trunc_buf = torch.empty((steps, k), dtype=torch.bool, device=device)

        obs, g_state = env.reset(cfg.seed)
        history = []
        total_episodes = 0
        total_team_wins = 0
        total_pursuer_wins = 0
        total_runner_wins = 0
        t0 = time.perf_counter()

        for upd in range(1, updates + 1):
            upd_wins = 0
            upd_eps = 0
            with torch.no_grad():
                for step in range(steps):
                    obs_buf[step].copy_(obs)
                    g_buf[step].copy_(g_state)
                    if role_split:
                        ap, lp_p, vp = policies["pursuer"].act(obs, g_state)
                        ar, lp_r, vr = policies["runner"].act(obs, g_state)
                        act = torch.cat((ap[:, :1], ar[:, 1:]), dim=1)
                        logp = torch.cat((lp_p[:, :1], lp_r[:, 1:]), dim=1)
                        val = torch.cat((vp[:, :1], vr[:, 1:]), dim=1)
                    else:
                        act, logp, val = policies["shared"].act(obs, g_state)
                    act_buf[step].copy_(act)
                    logp_buf[step].copy_(logp)
                    val_buf[step].copy_(val)

                    out = env.step(act)
                    rew_buf[step].copy_(out["rewards"])
                    term_buf[step].copy_(out["terminated"])
                    trunc_buf[step].copy_(out["truncated"])

                    # Pre-reset value for exact truncation bootstrap on ended arenas
                    done_k = out["done"]
                    if done_k.any():
                        upd_eps += int(done_k.sum().item())
                        w = out["winners"][done_k]
                        if cfg.mode == "tag":
                            p_won = int(w[:, 0].sum().item())
                            r_won = int(w[:, 1:].any(dim=-1).sum().item())
                            total_pursuer_wins += p_won
                            total_runner_wins += r_won
                            upd_wins += p_won
                        elif cfg.mode == "coop_switch":
                            cw = int(w.all(dim=-1).sum().item())
                            total_team_wins += cw
                            upd_wins += cw
                        else:
                            tw = int(w.any(dim=-1).sum().item())
                            total_team_wins += tw
                            upd_wins += tw

                    if role_split:
                        _, np_v = policies["pursuer"](out["next_obs"], out["next_global_state"])
                        _, nr_v = policies["runner"](out["next_obs"], out["next_global_state"])
                        nv = torch.cat((np_v[:, :1], nr_v[:, 1:]), dim=1)
                    else:
                        _, nv = policies["shared"](out["next_obs"], out["next_global_state"])
                    next_val_buf[step].copy_(nv)

                    obs, g_state = out["obs"], out["global_state"]

                term_km = term_buf.unsqueeze(-1).expand(steps, k, m)
                trunc_km = trunc_buf.unsqueeze(-1).expand(steps, k, m)
                adv, ret = compute_gae_truncated(
                    rew_buf, val_buf, next_val_buf, term_km, trunc_km, gamma=gamma, lam=lam
                )

            if role_split:
                loss_p = _ppo_update_slice(
                    policies["pursuer"], opt_p, obs_buf, g_buf, act_buf, logp_buf, adv, ret,
                    agent_slice=slice(0, 1), epochs=epochs, minibatch=minibatch, clip=clip, entropy_coef=entropy_coef,
                )
                loss_r = _ppo_update_slice(
                    policies["runner"], opt_r, obs_buf, g_buf, act_buf, logp_buf, adv, ret,
                    agent_slice=slice(1, m), epochs=epochs, minibatch=minibatch, clip=clip, entropy_coef=entropy_coef,
                )
                policies["pursuer"].update_stats(obs_buf, g_buf)
                policies["runner"].update_stats(obs_buf, g_buf)
                mean_loss = 0.5 * (loss_p + loss_r)
            else:
                mean_loss = _ppo_update_slice(
                    policies["shared"], opt_s, obs_buf, g_buf, act_buf, logp_buf, adv, ret,
                    agent_slice=None, epochs=epochs, minibatch=minibatch, clip=clip, entropy_coef=entropy_coef,
                )
                policies["shared"].update_stats(obs_buf, g_buf)

            total_episodes += upd_eps
            if upd in (1, updates // 2, updates):
                history.append(
                    {
                        "update": upd,
                        "mean_step_reward": round(float(rew_buf.mean().item()), 4),
                        "agent0_mean_step_reward": round(float(rew_buf[:, :, 0].mean().item()), 4),
                        "update_episodes": upd_eps,
                        "update_wins": upd_wins,
                        "loss": round(mean_loss, 4),
                    }
                )

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        total_agent_steps = updates * steps * k * m
        total_controls = total_agent_steps * cfg.step_repeat

    return {
        "mode": cfg.mode,
        "algo": algo,
        "seed": cfg.seed,
        "device": str(device),
        "num_arenas": k,
        "num_agents": m,
        "updates": updates,
        "steps_per_update": steps,
        "total_agent_decisions": total_agent_steps,
        "total_controls": total_controls,
        "elapsed_s": round(elapsed_s, 3),
        "controls_per_sec": round(total_controls / max(elapsed_s, 1e-6), 1),
        "episodes_completed": total_episodes,
        "team_or_race_wins": total_team_wins,
        "pursuer_wins": total_pursuer_wins,
        "runner_wins": total_runner_wins,
        "final_mean_step_reward": history[-1]["mean_step_reward"] if history else 0.0,
        "characters": list(cfg.characters),
        "history": history,
        "policies": policies,
    }


def train_marl_reverse_curriculum(
    cfg: MarlConfig,
    algo: str,
    *,
    num_stages: int = 4,
    steps: int = 32,
    updates_per_stage: int = 20,
    hidden: int = 192,
) -> dict[str, object]:
    """Train MARL progressively from geometric platform-top anchors near goal back to full start."""
    anchors = extract_reverse_curriculum_spawns(cfg.level, cfg.variant, num_stages=num_stages)
    stages_out = []
    policies = None
    total_controls = 0
    total_elapsed = 0.0
    for idx, anchor in enumerate(anchors):
        is_full_start = idx == len(anchors) - 1
        stage_cfg = MarlConfig(
            level=cfg.level,
            variant=cfg.variant,
            mode=cfg.mode,
            num_arenas=cfg.num_arenas,
            num_agents=cfg.num_agents,
            max_steps=cfg.max_steps,
            step_repeat=cfg.step_repeat,
            action_preset=cfg.action_preset,
            action_head=cfg.action_head,
            body_collision=cfg.body_collision,
            collision_radius=cfg.collision_radius,
            collision_restitution=cfg.collision_restitution,
            characters=cfg.characters,
            spawn_override=None if is_full_start else anchor,
            use_gpu=cfg.use_gpu,
            seed=cfg.seed + idx * 17,
        )
        res = train_marl_run(
            stage_cfg,
            algo,
            steps=steps,
            updates=updates_per_stage,
            hidden=hidden,
            init_policies=policies,
        )
        policies = res.pop("policies")
        total_controls += int(res["total_controls"])
        total_elapsed += float(res["elapsed_s"])
        stages_out.append(
            {
                "stage_index": idx,
                "is_full_start": is_full_start,
                "spawn_anchor": list(anchor),
                "controls_per_sec": res["controls_per_sec"],
                "episodes_completed": res["episodes_completed"],
                "team_or_race_wins": res["team_or_race_wins"],
                "final_mean_step_reward": res["final_mean_step_reward"],
            }
        )
    return {
        "mode": cfg.mode,
        "algo": algo,
        "action_head": cfg.action_head,
        "body_collision": cfg.body_collision,
        "characters": list(cfg.characters),
        "level": cfg.level.name,
        "num_stages": len(anchors),
        "total_controls": total_controls,
        "total_elapsed_s": round(total_elapsed, 3),
        "controls_per_sec": round(total_controls / max(total_elapsed, 1e-6), 1),
        "stages": stages_out,
        "full_start_wins": stages_out[-1]["team_or_race_wins"] if stages_out else 0,
        "full_start_episodes": stages_out[-1]["episodes_completed"] if stages_out else 0,
        "policies": policies,
    }


def run_benchmark_suite(args) -> dict[str, object]:
    results: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "level": args.level.name,
        "device": "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu",
        "num_arenas": args.num_arenas,
        "num_agents": args.num_agents,
        "steps": args.steps,
        "updates": args.updates,
        "seeds": list(args.seeds),
        "competitive_race_study": {},
        "all_modes_validation": {},
    }

    # 1. Competitive Race-to-Star study: train IPPO, MAPPO, CommMAPPO across seeds + Round-Robin Elo Tournament
    algos = ("ippo", "mappo", "comm_mappo")
    trained_for_tournament: dict[str, object] = {"Random": None}
    algo_summaries = {}

    for algo in algos:
        seed_metrics = []
        best_policy = None
        best_wins = -1
        for s in args.seeds:
            cfg = MarlConfig(
                level=args.level,
                variant=args.variant,
                mode="race",
                num_arenas=args.num_arenas,
                num_agents=args.num_agents,
                max_steps=args.max_steps,
                step_repeat=args.repeat,
                action_preset=args.preset,
                use_gpu=not args.cpu,
                seed=s,
            )
            print(f"[marl-race] algo={algo} seed={s}", flush=True)
            out = train_marl_run(cfg, algo, steps=args.steps, updates=args.updates, hidden=args.hidden)
            pol = out.pop("policies")["shared"].to("cpu")
            if out["team_or_race_wins"] >= best_wins:
                best_wins = out["team_or_race_wins"]
                best_policy = pol
            print(
                f"  -> {out['controls_per_sec']:.0f} ctrl/s | wins={out['team_or_race_wins']}/{out['episodes_completed']} | "
                f"final_rew={out['final_mean_step_reward']:.4f}",
                flush=True,
            )
            seed_metrics.append(out)

        trained_for_tournament[algo.upper()] = best_policy
        win_rates = [r["team_or_race_wins"] / max(r["episodes_completed"], 1) for r in seed_metrics]
        algo_summaries[algo] = {
            "controls_per_sec_mean": round(float(np.mean([r["controls_per_sec"] for r in seed_metrics])), 1),
            "win_rate_mean": float(np.mean(win_rates)),
            "win_rate_iqm": interquartile_mean(win_rates),
            "win_rate_ci95": bootstrap_ci(win_rates, seed=10),
            "final_reward_mean": float(np.mean([r["final_mean_step_reward"] for r in seed_metrics])),
            "runs": seed_metrics,
        }

    tourney_cfg = MarlConfig(
        level=args.level,
        variant=args.variant,
        mode="race",
        num_arenas=args.num_arenas,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        step_repeat=args.repeat,
        action_preset=args.preset,
        use_gpu=not args.cpu,
        seed=9000,
    )
    print(f"[marl-tournament] running {args.tournament_matches} matches per pair...", flush=True)
    tournament = evaluate_marl_tournament(
        tourney_cfg,
        trained_for_tournament,
        matches_per_pair=args.tournament_matches,
        seed=9000,
        deterministic=False,
    )
    print("  Elo ratings:", tournament["bradley_terry_elo"], flush=True)
    results["competitive_race_study"] = {
        "algorithms": algo_summaries,
        "tournament": tournament,
    }

    # 2. Validate all four modes empirically (coin_hoard, tag, coop_switch + race already above)
    for mode in ("coin_hoard", "tag", "coop_switch"):
        cfg = MarlConfig(
            level=args.level,
            variant=args.variant,
            mode=mode,
            num_arenas=args.num_arenas,
            num_agents=args.num_agents,
            max_steps=args.max_steps,
            step_repeat=args.repeat,
            action_preset=args.preset,
            use_gpu=not args.cpu,
            seed=args.seeds[0],
        )
        print(f"[marl-mode] validating mode={mode} with CommMAPPO...", flush=True)
        out = train_marl_run(cfg, "comm_mappo", steps=args.steps, updates=args.updates, hidden=args.hidden)
        out.pop("policies", None)
        print(
            f"  -> {out['controls_per_sec']:.0f} ctrl/s | eps={out['episodes_completed']} | "
            f"team_wins={out['team_or_race_wins']} | p_wins={out['pursuer_wins']} | r_wins={out['runner_wins']} | "
            f"rew={out['final_mean_step_reward']:.4f}",
            flush=True,
        )
        results["all_modes_validation"][mode] = out

    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "tutorial.json")
    p.add_argument("--variant", default="")
    p.add_argument("--mode", choices=["race", "coin_hoard", "tag", "coop_switch"], default="race")
    p.add_argument("--algo", choices=["ippo", "mappo", "comm_mappo"], default="comm_mappo")
    p.add_argument("--preset", default="compact21")
    p.add_argument("--action-head", choices=["flat", "factorized"], default="flat")
    p.add_argument("--body-collision", action="store_true", help="enable native 3D agent-vs-agent elastic body collision")
    p.add_argument("--characters", default="", help="comma-separated per-slot characters, e.g. mario,luigi,wario,yoshi")
    p.add_argument("--reverse-curriculum", action="store_true", help="progressive geometric reverse-curriculum spawning")
    p.add_argument("--curriculum-stages", type=int, default=4)
    p.add_argument("--num-arenas", type=int, default=64)
    p.add_argument("--num-agents", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=350)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--tournament-matches", type=int, default=40)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--benchmark-suite", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "marl_benchmark_20261216.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.benchmark_suite:
        payload = run_benchmark_suite(args)
    else:
        chars = tuple(c.strip().lower() for c in args.characters.split(",") if c.strip())
        cfg = MarlConfig(
            level=args.level,
            variant=args.variant,
            mode=args.mode,
            num_arenas=args.num_arenas,
            num_agents=args.num_agents,
            max_steps=args.max_steps,
            step_repeat=args.repeat,
            action_preset=args.preset,
            action_head=args.action_head,
            body_collision=args.body_collision,
            characters=chars,
            use_gpu=not args.cpu,
            seed=args.seeds[0],
        )
        if args.reverse_curriculum:
            payload = train_marl_reverse_curriculum(
                cfg, args.algo, num_stages=args.curriculum_stages, steps=args.steps,
                updates_per_stage=max(1, args.updates // max(args.curriculum_stages, 1)),
                hidden=args.hidden,
            )
        else:
            payload = train_marl_run(cfg, args.algo, steps=args.steps, updates=args.updates, hidden=args.hidden)
        payload.pop("policies", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved MARL report to {args.out}")


if __name__ == "__main__":
    main()
