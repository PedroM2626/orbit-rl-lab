"""Offline RL & Offline-to-Online Benchmark on Genuine Super Mario Galaxy 1 (inspired by mujoco-walker Phase 4).

Collects a genuine mixed-quality offline dataset (50% trained teacher + 50% exploratory
rollouts — zero synthetic data) on `levels/sweet_sweet_original.json` (`scenario_1`), then
compares across 3 seeds (`42, 43, 44`) on unseen evaluation seeds (`seed + 1000`):
  1. `random_floor`           -- uniform random baseline
  2. `offline_bc`             -- Behavioral Cloning (cross-entropy on fixed dataset)
  3. `offline_cql_discrete`   -- Conservative Q-Learning (Bellman TD + logsumexp OOD penalty)
  4. `scratch_ppo_524k`       -- Online GPU PPO from scratch (524,288 controls)
  5. `o2o_bc_to_ppo_524k`     -- Offline BC warmstart + Online GPU PPO fine-tuning (524,288 controls)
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

from mario_rl.action_heads import ActionHeadPolicy, compute_gae_truncated, controls_to_held
from mario_rl.env import BatchEnv
from mario_rl.gpu import GpuBatchEnv
from mario_rl.wrappers import action_table
import benchmark_action_spaces as bas
import benchmark_rlops_and_lab_galaxy as rlops
import train_sunshine_secret_pure_rl as sun


class DiscreteQNet(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int = 21, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def collect_mixed_offline_dataset(
    teacher: ActionHeadPolicy,
    obs_norm: tuple[torch.Tensor, torch.Tensor],
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    max_steps: int,
    target_transitions: int = 32768,
    seed: int = 777,
) -> dict[str, np.ndarray]:
    """Collect genuine mixed-quality offline transitions (50% teacher, 50% epsilon-exploratory)."""
    device = next(teacher.parameters()).device
    teacher.eval()
    mean, std = obs_norm[0].to(device), obs_norm[1].to(device)
    table = action_table("compact21")[:, :5].astype(np.float32)
    num_envs = 64
    n_steps = max(1, target_transitions // num_envs)
    rng = np.random.default_rng(seed)

    s_list, a_list, r_list, ns_list, term_list = [], [], [], [], []
    with BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed) as env:
        env.reset(seed)
        feat = sun.Featurizer(num_envs, max_steps)
        obs = feat(env)
        best_dist = np.linalg.norm(env.observations[:, :3] * 50.0 - goal_np, axis=1)
        prev_hp = np.rint(env.observations[:, 13] * 8.0)

        for step in range(n_steps):
            xn = ((torch.tensor(obs, dtype=torch.float32, device=device) - mean) / std).clamp(-10.0, 10.0)
            a_teach, _, _, _ = teacher.act(xn, deterministic=False)
            acts = a_teach.cpu().numpy().astype(np.int64)
            # Half of the envs run exploratory random perturbations (mixed-quality offline dataset)
            rand_mask = (np.arange(num_envs) >= num_envs // 2) & (rng.random(num_envs) < 0.5)
            if rand_mask.any():
                acts[rand_mask] = rng.integers(0, len(table), size=int(rand_mask.sum()))

            ctrl = table[acts]
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            nxt_raw, rew, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            ended = term | trunc
            pos = nxt_raw[:, :3] * 50.0
            dist = np.linalg.norm(pos - goal_np, axis=1)
            grounded = (~ended) & (nxt_raw[:, 12] > 0.5)
            gain = np.where(grounded, np.clip(best_dist - dist, 0.0, 4.0), 0.0)
            cur_hp = np.rint(nxt_raw[:, 13] * 8.0)
            dmg = (~ended) & (cur_hp < prev_hp)
            shaped = (rew + 3.0 * term - (trunc & ~term).astype(np.float32) + 0.1 * gain - dmg.astype(np.float32)).astype(np.float32)
            nxt_obs = feat(env)

            s_list.append(obs.astype(np.float32))
            a_list.append(acts)
            r_list.append(shaped)
            ns_list.append(nxt_obs.astype(np.float32))
            term_list.append(term.astype(np.float32))

            landed = np.where(grounded, np.minimum(best_dist, dist), best_dist)
            if ended.any():
                env.reset_done(ended, seed=seed + step * num_envs + 13)
                nxt_obs = feat(env)
                reset_d = np.linalg.norm(env.observations[:, :3] * 50.0 - goal_np, axis=1)
                best_dist = np.where(ended, reset_d, landed)
                prev_hp = np.rint(env.observations[:, 13] * 8.0)
            else:
                best_dist = landed
                prev_hp = cur_hp
            obs = nxt_obs

    return {
        "s": np.concatenate(s_list, axis=0),
        "a": np.concatenate(a_list, axis=0),
        "r": np.concatenate(r_list, axis=0),
        "ns": np.concatenate(ns_list, axis=0),
        "term": np.concatenate(term_list, axis=0),
    }


@torch.no_grad()
def eval_discrete_actor(
    act_fn,
    level: Path,
    variant: str,
    goal_np: np.ndarray,
    *,
    max_steps: int,
    eval_seed: int,
    episodes: int = 32,
    max_decisions: int = 240,
) -> dict[str, object]:
    table = action_table("compact21")[:, :5].astype(np.float32)
    best_dists = np.full(episodes, np.inf, dtype=np.float64)
    returns = np.zeros(episodes, dtype=np.float64)
    wins = 0
    done = np.zeros(episodes, dtype=bool)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        env.reset(eval_seed)
        feat = sun.Featurizer(episodes, max_steps)
        pos0 = env.observations[:, :3] * 50.0
        start_d = float(np.mean(np.linalg.norm(pos0 - goal_np, axis=1)))
        best_dists = np.minimum(best_dists, np.linalg.norm(pos0 - goal_np, axis=1))
        for _ in range(max_decisions):
            acts = act_fn(feat(env))
            ctrl = table[acts]
            held = ctrl.copy()
            held[:, [2, 4]] = 0.0
            _, rew, term, trunc, _ = env.step_repeat(ctrl, held, 2)
            live = ~done
            pos = env.observations[:, :3] * 50.0
            best_dists[live] = np.minimum(best_dists[live], np.linalg.norm(pos[live] - goal_np, axis=1))
            returns[live] += rew[live]
            for idx in np.flatnonzero(live & (term | trunc)):
                if term[idx] and not trunc[idx] and env.state(int(idx)).get("success", False):
                    wins += 1
                done[idx] = True
            if done.all():
                break
    return {
        "episodes": episodes,
        "wins": wins,
        "success_rate": round(wins / episodes, 4),
        "start_goal_dist_m": round(start_d, 3),
        "closest_goal_dist_m_mean": round(float(best_dists.mean()), 3),
        "closest_goal_dist_m_best": round(float(best_dists.min()), 3),
        "net_progress_m_mean": round(start_d - float(best_dists.mean()), 3),
        "mean_return": round(float(returns.mean()), 3),
    }


def train_bc_policy(
    ds: dict[str, np.ndarray],
    mean: torch.Tensor,
    std: torch.Tensor,
    seed: int,
    device: torch.device,
    *,
    epochs: int = 35,
    batch_size: int = 512,
) -> ActionHeadPolicy:
    torch.manual_seed(seed)
    pol = ActionHeadPolicy(ds["s"].shape[1], head_type="flat", flat_preset="compact21", hidden=256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    s_t = ((torch.tensor(ds["s"], device=device) - mean) / std).clamp(-10.0, 10.0)
    a_t = torch.tensor(ds["a"], dtype=torch.long, device=device)
    n = len(s_t)
    pol.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for idx in perm.split(batch_size):
            h, _ = pol.encode(s_t[idx])
            logits = pol.policy_head(h)
            loss = F.cross_entropy(logits, a_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return pol


def train_cql_discrete(
    ds: dict[str, np.ndarray],
    mean: torch.Tensor,
    std: torch.Tensor,
    seed: int,
    device: torch.device,
    *,
    cql_alpha: float = 0.5,
    gamma: float = 0.995,
    steps: int = 2500,
    batch_size: int = 256,
) -> DiscreteQNet:
    torch.manual_seed(seed)
    obs_dim = ds["s"].shape[1]
    q = DiscreteQNet(obs_dim, 21, 256).to(device)
    q_targ = DiscreteQNet(obs_dim, 21, 256).to(device)
    q_targ.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=3e-4)

    s_t = ((torch.tensor(ds["s"], device=device) - mean) / std).clamp(-10.0, 10.0)
    ns_t = ((torch.tensor(ds["ns"], device=device) - mean) / std).clamp(-10.0, 10.0)
    a_t = torch.tensor(ds["a"], dtype=torch.long, device=device)
    r_t = torch.tensor(ds["r"], dtype=torch.float32, device=device)
    term_t = torch.tensor(ds["term"], dtype=torch.float32, device=device)
    n = len(s_t)

    q.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        q_all = q(s_t[idx])
        q_act = q_all.gather(1, a_t[idx].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = q_targ(ns_t[idx]).max(dim=-1).values
            target = r_t[idx] + gamma * (1.0 - term_t[idx]) * next_q
        td_loss = F.smooth_l1_loss(q_act, target)
        # Conservative Q-Learning regularizer (Kumar et al. 2020)
        cql_loss = (torch.logsumexp(q_all, dim=-1) - q_act).mean()
        loss = td_loss + cql_alpha * cql_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 5.0)
        opt.step()
        if step % 200 == 0:
            q_targ.load_state_dict(q.state_dict())
    return q


def finetune_ppo_online(
    init_policy: ActionHeadPolicy | None,
    mean: torch.Tensor,
    std: torch.Tensor,
    level: Path,
    variant: str,
    seed: int,
    *,
    updates: int = 32,
    work_dir: Path,
) -> ActionHeadPolicy:
    device = mean.device
    torch.manual_seed(seed)
    derived, chosen_var, goal_np, max_steps = bas.prepare_pure_rl_level(
        level, variant, work_dir / f"o2o_{seed}_{init_policy is not None}", idle_steps=300
    )
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)
    obs_dim = sun.FEATURE_DIM
    pol = init_policy if init_policy is not None else ActionHeadPolicy(obs_dim, head_type="flat", flat_preset="compact21", hidden=256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=2e-4, eps=1e-5)
    num_envs, steps = 256, 32
    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    obs_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    nxt_buf = torch.empty((steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    lp_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    term_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    clocks = torch.tensor([1, 2, 3, 4, 6], dtype=torch.float32, device=device) * (2.0 * math.pi / 120.0)
    t_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)

    def feat_gpu(raw, rays, sa):
        ang = sa[:, None] * clocks[None, :]
        clk = torch.cat([torch.sin(ang), torch.cos(ang), (sa / max(max_steps, 1))[:, None]], dim=-1)
        return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), clk], dim=-1)

    with GpuBatchEnv(derived, num_envs, chosen_var, seed) as env:
        env.reset(seed)
        env.sense_body(rays_np, 12.0, out=ray_buf)
        obs = feat_gpu(env.observations, ray_buf, t_steps)
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)
        for upd in range(updates):
            for t in range(steps):
                xn = ((obs - mean) / std).clamp(-10.0, 10.0)
                with torch.no_grad():
                    acts, lp, val, first = pol.act(xn, deterministic=False)
                held = controls_to_held(first)
                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, 2, seed=seed + upd * steps + t + 1
                )
                t_steps = t_steps + 2.0
                ended = term | trunc
                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = rew + 3.0 * (term & (~win_m)).float() - (trunc & (~term) & (~win_m)).float() + 0.1 * gain - dmg.float()
                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                env.sense_body(rays_np, 12.0, out=ray_buf)
                nxt_reached = feat_gpu(reached, ray_buf, t_steps)
                nxt_obs = feat_gpu(env.observations, ray_buf, torch.where(ended, torch.zeros_like(t_steps), t_steps))

                obs_buf[t] = xn
                nxt_buf[t] = ((nxt_reached - mean) / std).clamp(-10.0, 10.0)
                act_buf[t] = acts
                lp_buf[t] = lp
                val_buf[t] = val
                rew_buf[t] = shaped
                term_buf[t] = term
                trunc_buf[t] = trunc
                t_steps = torch.where(ended, torch.zeros_like(t_steps), t_steps)
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)
                obs = nxt_obs

            with torch.no_grad():
                _, last_v = pol.encode(((obs - mean) / std).clamp(-10.0, 10.0))
                next_v = torch.empty_like(val_buf)
                next_v[:-1] = val_buf[1:]
                next_v[-1] = last_v
                _, tv = pol.encode(nxt_buf.reshape(-1, obs_dim))
                next_v = torch.where(trunc_buf & (~term_buf), tv.reshape(steps, num_envs), next_v)
                adv, ret = compute_gae_truncated(rew_buf, val_buf, next_v, term_buf, trunc_buf, gamma=0.995, lam=0.95)

            b_obs, b_act, b_lp, b_adv, b_ret = obs_buf.reshape(-1, obs_dim), act_buf.reshape(-1), lp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
            for _ in range(3):
                for idx in torch.randperm(len(b_obs), device=device).split(2048):
                    nlp, ent, nv = pol.evaluate_actions(b_obs[idx], b_act[idx])
                    ratio = (nlp - b_lp[idx]).exp()
                    pg = -torch.minimum(ratio * b_adv[idx], ratio.clamp(0.8, 1.2) * b_adv[idx]).mean()
                    loss = pg + 0.5 * F.mse_loss(nv, b_ret[idx]) - 0.01 * ent.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()
    return pol


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "sweet_sweet_original.json")
    p.add_argument("--variant", default="scenario_1")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "offline_rl_galaxy_20261217.json")
    args = p.parse_args(argv)

    if not args.level.is_file():
        raise FileNotFoundError(f"Genuine retail level missing: {args.level}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = json.loads(args.level.read_text(encoding="utf-8-sig"))
    sel = next(v for v in data["variants"] if v["id"] == args.variant)
    goal_np = np.asarray(
        next(c["position"] for c in data["collectibles"] if c["id"] == sel["goal_star"]),
        dtype=np.float32,
    )
    max_steps = int(data.get("max_steps", 2400))

    with tempfile.TemporaryDirectory(prefix="orbit_offline_") as tmp:
        tmp_dir = Path(tmp)
        print("=== 1. Training behavioral teacher & collecting 32,768 genuine mixed transitions ===", flush=True)
        teach_row, teacher, teach_norm = rlops.train_ppo_delta(
            args.level, args.variant, 101, head_type="flat", updates=64, work_dir=tmp_dir
        )
        ds = collect_mixed_offline_dataset(
            teacher, teach_norm, args.level, args.variant, goal_np,
            max_steps=max_steps, target_transitions=32768, seed=777,
        )
        mean = torch.tensor(ds["s"].mean(axis=0), dtype=torch.float32, device=device)
        std = torch.tensor(np.maximum(ds["s"].std(axis=0), 1e-3), dtype=torch.float32, device=device)
        print(f"  Teacher net progress={teach_row['eval_audit']['net_progress_m_mean']:.2f}m | dataset N={len(ds['a'])}", flush=True)

        arms: dict[str, list[dict[str, object]]] = {
            "offline_bc": [],
            "offline_cql_discrete": [],
            "scratch_ppo_524k": [],
            "o2o_bc_to_ppo_524k": [],
        }
        for s in args.seeds:
            # BC
            bc_pol = train_bc_policy(ds, mean, std, s, device)
            bc_ev = eval_discrete_actor(
                lambda obs, m=bc_pol: m.act(((torch.tensor(obs, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10), deterministic=True)[0].cpu().numpy(),
                args.level, args.variant, goal_np, max_steps=max_steps, eval_seed=s + 1000,
            )
            arms["offline_bc"].append({"seed": s, **bc_ev})

            # Discrete CQL
            cql_q = train_cql_discrete(ds, mean, std, s, device)
            cql_ev = eval_discrete_actor(
                lambda obs, qm=cql_q: qm(((torch.tensor(obs, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10)).argmax(dim=-1).cpu().numpy(),
                args.level, args.variant, goal_np, max_steps=max_steps, eval_seed=s + 1000,
            )
            arms["offline_cql_discrete"].append({"seed": s, **cql_ev})

            # Scratch PPO (524k online controls)
            scr_pol = finetune_ppo_online(None, mean, std, args.level, args.variant, s, updates=32, work_dir=tmp_dir)
            scr_ev = eval_discrete_actor(
                lambda obs, m=scr_pol: m.act(((torch.tensor(obs, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10), deterministic=True)[0].cpu().numpy(),
                args.level, args.variant, goal_np, max_steps=max_steps, eval_seed=s + 1000,
            )
            arms["scratch_ppo_524k"].append({"seed": s, **scr_ev})

            # Offline-to-Online (BC -> PPO 524k online controls)
            o2o_pol = finetune_ppo_online(bc_pol, mean, std, args.level, args.variant, s, updates=32, work_dir=tmp_dir)
            o2o_ev = eval_discrete_actor(
                lambda obs, m=o2o_pol: m.act(((torch.tensor(obs, dtype=torch.float32, device=device) - mean) / std).clamp(-10, 10), deterministic=True)[0].cpu().numpy(),
                args.level, args.variant, goal_np, max_steps=max_steps, eval_seed=s + 1000,
            )
            arms["o2o_bc_to_ppo_524k"].append({"seed": s, **o2o_ev})
            print(
                f"  [offline s={s}] BC={bc_ev['net_progress_m_mean']:.2f}m | "
                f"CQL={cql_ev['net_progress_m_mean']:.2f}m | "
                f"ScratchPPO={scr_ev['net_progress_m_mean']:.2f}m | "
                f"O2O(BC->PPO)={o2o_ev['net_progress_m_mean']:.2f}m",
                flush=True,
            )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "level": args.level.name,
        "variant": args.variant,
        "retail_local_only": True,
        "offline_dataset_transitions": int(len(ds["a"])),
        "online_finetune_controls": 256 * 32 * 32 * 2,
        "seeds": list(args.seeds),
        "random_floor": rlops.evaluate_random_floor(args.level, args.variant, goal_np, episodes=32),
        "teacher_eval": teach_row["eval_audit"],
        "arms": {
            name: {
                "net_progress_m_mean": round(float(np.mean([r["net_progress_m_mean"] for r in rows])), 3),
                "closest_goal_dist_m_best": round(float(min(r["closest_goal_dist_m_best"] for r in rows)), 3),
                "mean_return": round(float(np.mean([r["mean_return"] for r in rows])), 3),
                "wins_total": int(sum(r["wins"] for r in rows)),
                "runs": rows,
            }
            for name, rows in arms.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Offline RL report to {args.out}")


if __name__ == "__main__":
    main()
