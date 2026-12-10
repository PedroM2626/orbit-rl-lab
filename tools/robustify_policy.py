"""Closed-loop RL robustification (PPO + perturbation/noise training + BC anchor) and 80-episode robustness grid.

Evaluates any `PolicyAgent` (GRU/MLP) checkpoint BEFORE and AFTER closed-loop robustification on five
canonical `full_start` conditions (16 episodes each = 80 episodes total):
  1. `nominal_greedy` (deterministic argmax)
  2. `nominal_sampled` (stochastic policy sampling)
  3. `action_noise_1pct_greedy` (1% random action replacement per step)
  4. `action_noise_2pct_greedy` (2% random action replacement per step)
  5. `start_delay_1_5_greedy` (1..5 frames of initial neutral delay before control)

Training uses ZERO human waypoints: shaping follows a self-discovered polyline built from the agent's
own `discovered_trajectory.json`, with online action-noise injection (1.5%) and random initial delays
(0..4 frames) plus a gentle KL/BC anchor so PPO learns closed-loop recovery without forgetting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv
from mario_rl.benchmark_suite import (
    BenchmarkConfig,
    InvariantRewardContract,
    PolylineRoute,
    erase_loops,
    native_vector_observation,
    resample_polyline,
)
from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
from mario_rl.rl_task import action_table


def _find_goal(level_path: Path, variant: str) -> np.ndarray:
    doc = json.loads(level_path.read_text(encoding="utf-8-sig"))
    vinfo = next((v for v in doc.get("variants", []) if v.get("id") == variant), doc["variants"][0])
    gid = vinfo.get("goal_star")
    for key in ("stars", "collectibles"):
        for item in doc.get(key, []):
            if gid and item.get("id") == gid and "position" in item:
                return np.asarray(item["position"], dtype=np.float64)
    return np.zeros(3, dtype=np.float64)


def eval_condition(
    agent: PolicyAgent,
    level_path: Path,
    variant: str,
    goal_pos: np.ndarray,
    *,
    obs_mode: str,
    action_preset: str,
    episodes: int = 16,
    max_steps: int = 2400,
    deterministic: bool = True,
    action_noise: float = 0.0,
    start_delay_range: tuple[int, int] = (0, 0),
    eval_seed: int = 1000,
) -> dict:
    table = action_table(action_preset)
    num_actions = len(table)
    sr = BenchmarkConfig().sensor_range
    rng = np.random.default_rng(eval_seed + 777)

    successes = 0
    clean_successes = 0
    best_dists = []
    ep_steps = []
    ep_hp = []

    agent.model.eval()
    with BatchEnv(str(level_path), variant=variant, num_envs=1, seed=eval_seed) as env:
        for ep in range(episodes):
            sd = eval_seed + ep
            env.reset(seed=sd)
            agent.hidden = None
            delay = int(rng.integers(start_delay_range[0], start_delay_range[1] + 1)) if start_delay_range[1] > 0 else 0
            pos = env.observations[0, :3].astype(np.float64) * 50.0
            best_d = float(np.linalg.norm(pos - goal_pos))
            succ = False
            st = {}
            for t in range(max_steps):
                obs = native_vector_observation(env, obs_mode, sensor_range=sr)
                if t < delay:
                    act_idx = 0
                else:
                    act_idx = int(agent.act(obs, deterministic=deterministic)[0])
                    if action_noise > 0.0 and rng.random() < action_noise:
                        act_idx = int(rng.integers(0, num_actions))
                _, _, term, trunc, _ = env.step(table[np.array([act_idx], dtype=np.int64)])
                pos = env.observations[0, :3].astype(np.float64) * 50.0
                best_d = min(best_d, float(np.linalg.norm(pos - goal_pos)))
                if bool(term[0] or trunc[0]):
                    st = env.state(0)
                    succ = bool(st.get("success", False))
                    break
            ep_steps.append(t + 1)
            best_dists.append(best_d)
            hp = float(st.get("health", env.observations[0, 13] * 8.0))
            dth = int(st.get("deaths", 0))
            ep_hp.append(hp)
            if succ:
                successes += 1
                if dth == 0 and hp >= 8.0:
                    clean_successes += 1

    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / max(1, episodes), 4),
        "clean_successes": clean_successes,
        "mean_steps": round(float(np.mean(ep_steps)), 1),
        "mean_best_goal_dist_m": round(float(np.mean(best_dists)), 2),
        "min_best_goal_dist_m": round(float(np.min(best_dists)), 2),
        "mean_hp": round(float(np.mean(ep_hp)), 2),
    }


def eval_robustness_grid(
    agent: PolicyAgent,
    level_path: Path,
    variant: str,
    goal_pos: np.ndarray,
    *,
    obs_mode: str,
    action_preset: str,
    episodes: int,
    max_steps: int,
) -> dict:
    grid = {
        "nominal_greedy": eval_condition(
            agent, level_path, variant, goal_pos,
            obs_mode=obs_mode, action_preset=action_preset,
            episodes=episodes, max_steps=max_steps, deterministic=True,
        ),
        "nominal_sampled": eval_condition(
            agent, level_path, variant, goal_pos,
            obs_mode=obs_mode, action_preset=action_preset,
            episodes=episodes, max_steps=max_steps, deterministic=False,
        ),
        "action_noise_1pct_greedy": eval_condition(
            agent, level_path, variant, goal_pos,
            obs_mode=obs_mode, action_preset=action_preset,
            episodes=episodes, max_steps=max_steps, deterministic=True, action_noise=0.01,
        ),
        "action_noise_2pct_greedy": eval_condition(
            agent, level_path, variant, goal_pos,
            obs_mode=obs_mode, action_preset=action_preset,
            episodes=episodes, max_steps=max_steps, deterministic=True, action_noise=0.02,
        ),
        "start_delay_1_5_greedy": eval_condition(
            agent, level_path, variant, goal_pos,
            obs_mode=obs_mode, action_preset=action_preset,
            episodes=episodes, max_steps=max_steps, deterministic=True, start_delay_range=(1, 5),
        ),
    }
    total_ep = sum(v["episodes"] for v in grid.values())
    total_ok = sum(v["successes"] for v in grid.values())
    grid["aggregate"] = {
        "total_episodes": total_ep,
        "total_successes": total_ok,
        "overall_success_rate": round(total_ok / max(1, total_ep), 4),
    }
    return grid


def collect_self_demo(level_path: Path, variant: str, traj_path: Path, obs_mode: str, action_preset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tdoc = json.loads(traj_path.read_text(encoding="utf-8-sig"))
    acts = np.asarray(tdoc["actions"], dtype=np.int64)
    root_seed = int(tdoc.get("root_seed", 0))
    table = action_table(str(tdoc.get("action_preset", action_preset)))
    sr = BenchmarkConfig().sensor_range
    obs_list, pos_list = [], []
    with BatchEnv(str(level_path), variant=variant, num_envs=1, seed=root_seed) as env:
        env.reset(seed=root_seed)
        for a in acts:
            obs_list.append(native_vector_observation(env, obs_mode, sensor_range=sr)[0].copy())
            pos_list.append((env.observations[0, :3].astype(np.float64) * 50.0).copy())
            _, _, term, trunc, _ = env.step(table[np.array([int(a)], dtype=np.int64)])
            if bool(term[0] or trunc[0]):
                break
    return np.asarray(obs_list, dtype=np.float32), acts[: len(obs_list)], np.asarray(pos_list, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--obs", default="lidar", choices=("vector", "lidar"))
    parser.add_argument("--action-preset", default="platformer54")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--transitions", type=int, default=1_200_000)
    parser.add_argument("--train-noise", type=float, default=0.015)
    parser.add_argument("--train-max-delay", type=int, default=4)
    parser.add_argument("--bc-coef", type=float, default=0.35)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--critic-warmup", type=int, default=0, help="Transitions to train critic-only before updating actor/GRU")
    parser.add_argument("--obs-jitter", type=float, default=0.0, help="Gaussian obs noise std added to BC anchor sequences")
    parser.add_argument("--delay-aug", action="store_true", help="Include 0..5-frame initial-delay augmented sequences in BC anchor")
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    goal_pos = _find_goal(args.level, args.variant)
    demo_obs, demo_acts, demo_pos = collect_self_demo(
        args.level, args.variant, args.trajectory, args.obs, args.action_preset
    )
    max_eval_steps = max(2400, len(demo_acts) + 400)

    # Self-discovered polyline route (zero human waypoints)
    cleaned = erase_loops(demo_pos, radius=1.5)
    wps = resample_polyline(cleaned, spacing=2.5)
    self_route = PolylineRoute(wps, corridor_radius=7.0, lookahead=14.0, lookbehind=5.0)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    pcfg = PolicyConfig(**ckpt["policy_config"]) if "policy_config" in ckpt else PolicyConfig(hidden=256, recurrent=True)
    pcfg.lr = args.lr
    pcfg.ent_coef = args.ent_coef
    agent = PolicyAgent(tuple(ckpt["obs_shape"]), int(ckpt["num_actions"]), pcfg, device=device)
    agent.model.load_state_dict(ckpt["model"])

    print(f"[Robustify] Evaluating BEFORE grid ({args.eval_episodes} eps x 5 conditions)...", flush=True)
    before_grid = eval_robustness_grid(
        agent, args.level, args.variant, goal_pos,
        obs_mode=args.obs, action_preset=args.action_preset,
        episodes=args.eval_episodes, max_steps=max_eval_steps,
    )
    print(f"[Robustify BEFORE] aggregate={before_grid['aggregate']}", flush=True)

    # Closed-loop PPO with action noise + start delay + self-route shaping + BC/KL anchor
    table = action_table(args.action_preset)
    num_actions = len(table)
    sr = BenchmarkConfig().sensor_range
    rng = np.random.default_rng(args.seed + 2026)

    obs_demo_t = torch.as_tensor(demo_obs, dtype=torch.float32, device=device)
    act_demo_t = torch.as_tensor(demo_acts, dtype=torch.long, device=device)
    # Optional start-delay augmented verified sequences (0..5 neutral frames prepended)
    aug_seqs: list[tuple[torch.Tensor, torch.Tensor]] = [(obs_demo_t, act_demo_t)]
    if args.delay_aug:
        with BatchEnv(str(args.level), variant=args.variant, num_envs=1, seed=0) as denv:
            for d_frames in range(1, 6):
                denv.reset(seed=0)
                d_obs, d_act = [], []
                ok_d = False
                for _ in range(d_frames):
                    d_obs.append(native_vector_observation(denv, args.obs, sensor_range=sr)[0].copy())
                    d_act.append(0)
                    denv.step(table[np.array([0], dtype=np.int64)])
                for a in demo_acts:
                    d_obs.append(native_vector_observation(denv, args.obs, sensor_range=sr)[0].copy())
                    d_act.append(int(a))
                    _, _, tm, tr, _ = denv.step(table[np.array([int(a)], dtype=np.int64)])
                    if bool(tm[0] or tr[0]):
                        st_d = denv.state(0)
                        ok_d = bool(st_d.get("success", False))
                        break
                if ok_d:
                    aug_seqs.append(
                        (
                            torch.as_tensor(np.asarray(d_obs, dtype=np.float32), device=device),
                            torch.as_tensor(np.asarray(d_act, dtype=np.int64), device=device),
                        )
                    )
        print(f"[Robustify] Built {len(aug_seqs)} verified delay-augmented self-demo sequences (0..5 frames).", flush=True)
    fast_gru = torch.nn.GRU(agent.model.feature_size, pcfg.hidden, num_layers=1).to(device)
    opt = torch.optim.Adam(agent.model.parameters(), lr=args.lr, eps=1e-5, fused=(device == "cuda"))
    critic_opt = torch.optim.Adam(agent.model.critic.parameters(), lr=3e-4, eps=1e-5, fused=(device == "cuda"))

    rollout_len = 64
    num_envs = args.num_envs
    transitions = 0
    best_agg = before_grid["aggregate"]["overall_success_rate"]
    best_state = {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()}
    t0 = time.perf_counter()

    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        environment = batch_env(str(args.level), args.variant, num_envs, args.seed, gpu=True)
    else:
        environment = BatchEnv(str(args.level), variant=args.variant, num_envs=num_envs, seed=args.seed)
    with environment as env:
        env.reset(seed=args.seed)
        obs = native_vector_observation(env, args.obs, sensor_range=sr)
        h_env = torch.zeros((num_envs, pcfg.hidden), dtype=torch.float32, device=device)
        delays = rng.integers(0, args.train_max_delay + 1, size=num_envs)
        ep_step = np.zeros(num_envs, dtype=np.int64)
        best_s = np.zeros(num_envs, dtype=np.float64)
        prev_hp = env.observations[:, 13].astype(np.float64) * 8.0
        train_stars = 0

        next_eval = max(300_000, args.transitions // 4)
        while transitions < args.transitions:
            buf_obs = np.empty((rollout_len, num_envs, obs.shape[1]), dtype=np.float32)
            buf_act = np.empty((rollout_len, num_envs), dtype=np.int64)
            buf_logp = np.empty((rollout_len, num_envs), dtype=np.float32)
            buf_val = np.empty((rollout_len, num_envs), dtype=np.float32)
            buf_rew = np.empty((rollout_len, num_envs), dtype=np.float32)
            buf_done = np.empty((rollout_len, num_envs), dtype=np.float32)
            h_init = h_env.detach().clone()

            agent.model.eval()
            for t in range(rollout_len):
                buf_obs[t] = obs
                with torch.no_grad():
                    x_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                    logits, val, h_next = agent.model(x_t, h_env)
                    dist = torch.distributions.Categorical(logits=logits)
                    a_t = dist.sample()
                    lp_t = dist.log_prob(a_t)
                act_np = a_t.cpu().numpy()
                exec_np = act_np.copy()
                # Inject start delay and action noise into executed actions (closed-loop perturbation)
                in_delay = ep_step < delays
                if in_delay.any():
                    exec_np[in_delay] = 0
                if args.train_noise > 0.0:
                    noisy = (~in_delay) & (rng.random(num_envs) < args.train_noise)
                    if noisy.any():
                        exec_np[noisy] = rng.integers(0, num_actions, size=int(noisy.sum()))

                _, _, term, trunc, _ = env.step(table[exec_np])
                pos = env.observations[:, :3].astype(np.float64) * 50.0
                hp_now = env.observations[:, 13].astype(np.float64) * 8.0
                dmg = np.maximum(0.0, prev_hp - hp_now)
                prev_hp = hp_now

                rew = -dmg
                # Self-route dense shaping (zero human waypoints)
                route_len = float(getattr(self_route, "length", getattr(self_route, "total_length", 1.0)))
                for i in range(num_envs):
                    s_loc = self_route.locate(pos[i])
                    if s_loc is not None and s_loc > best_s[i]:
                        rew[i] += 25.0 * (s_loc - best_s[i]) / max(1.0, route_len)
                        best_s[i] = s_loc
                done = term | trunc | (ep_step + 1 >= max_eval_steps)
                if term.any():
                    for i in np.flatnonzero(term):
                        st = env.state(int(i))
                        if st.get("success", False):
                            rew[int(i)] += 50.0
                            train_stars += 1

                buf_act[t] = act_np
                buf_logp[t] = lp_t.cpu().numpy()
                buf_val[t] = val.squeeze(-1).cpu().numpy()
                buf_rew[t] = rew.astype(np.float32)
                buf_done[t] = done.astype(np.float32)

                ep_step += 1
                h_env = h_next
                if done.any():
                    env.reset_done(done, seed=int(rng.integers(0, 10_000_000)))
                    h_env[torch.as_tensor(done, device=device)] = 0.0
                    ep_step[done] = 0
                    best_s[done] = 0.0
                    delays[done] = rng.integers(0, args.train_max_delay + 1, size=int(done.sum()))
                    prev_hp[done] = env.observations[done, 13].astype(np.float64) * 8.0
                obs = native_vector_observation(env, args.obs, sensor_range=sr)
                transitions += num_envs

            # GAE
            with torch.no_grad():
                x_last = torch.as_tensor(obs, dtype=torch.float32, device=device)
                _, last_val, _ = agent.model(x_last, h_env)
                last_v = last_val.squeeze(-1).cpu().numpy()
            adv = np.zeros_like(buf_rew)
            gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(rollout_len)):
                nxt_v = last_v if t == rollout_len - 1 else buf_val[t + 1]
                mask = 1.0 - buf_done[t]
                delta = buf_rew[t] + 0.997 * nxt_v * mask - buf_val[t]
                gae = delta + 0.997 * 0.95 * mask * gae
                adv[t] = gae
            ret = adv + buf_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # PPO + BC anchor update (fast cuDNN GRU for sequence pass)
            agent.model.train()
            b_obs = torch.as_tensor(buf_obs, dtype=torch.float32, device=device)
            b_act = torch.as_tensor(buf_act, dtype=torch.long, device=device)
            b_old_lp = torch.as_tensor(buf_logp, dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(ret, dtype=torch.float32, device=device)
            b_done = torch.as_tensor(buf_done, dtype=torch.float32, device=device)

            in_warmup = transitions <= args.critic_warmup
            for _ in range(3):
                # Recurrent rollout forward
                h_cur = h_init.clone()
                logits_list, val_list = [], []
                for t in range(rollout_len):
                    lg, vl, h_cur = agent.model(b_obs[t], h_cur)
                    logits_list.append(lg)
                    val_list.append(vl.squeeze(-1))
                    h_cur = h_cur * (1.0 - b_done[t].unsqueeze(-1))
                lg_all = torch.stack(logits_list, dim=0)
                vl_all = torch.stack(val_list, dim=0)
                vf_loss = 0.5 * F.mse_loss(vl_all, b_ret)

                if in_warmup:
                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.model.critic.parameters(), 0.5)
                    critic_opt.step()
                    continue

                dist = torch.distributions.Categorical(logits=lg_all)
                new_lp = dist.log_prob(b_act)
                ratio = (new_lp - b_old_lp).exp()
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 0.90, 1.10) * b_adv
                ppo_loss = -torch.min(surr1, surr2).mean()
                ent = dist.entropy().mean()

                # Perturbation-augmented self-imitation anchor (keeps nominal + delayed trajectories sharp)
                with torch.no_grad():
                    fast_gru.weight_ih_l0.copy_(agent.model.memory.weight_ih)
                    fast_gru.weight_hh_l0.copy_(agent.model.memory.weight_hh)
                    fast_gru.bias_ih_l0.copy_(agent.model.memory.bias_ih)
                    fast_gru.bias_hh_l0.copy_(agent.model.memory.bias_hh)
                seq_o, seq_a = aug_seqs[int(rng.integers(0, len(aug_seqs)))]
                if args.obs_jitter > 0.0:
                    seq_o = seq_o + torch.randn_like(seq_o) * args.obs_jitter
                d_feats = agent.model.encode(seq_o).unsqueeze(1)
                d_out, _ = fast_gru(d_feats)
                d_logits = agent.model.actor(d_out.squeeze(1))
                bc_loss = F.cross_entropy(d_logits, seq_a)

                total_loss = ppo_loss + 0.5 * vf_loss - args.ent_coef * ent + args.bc_coef * bc_loss
                opt.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
                opt.step()

            if transitions >= next_eval or transitions >= args.transitions:
                dt = time.perf_counter() - t0
                grid = eval_robustness_grid(
                    agent, args.level, args.variant, goal_pos,
                    obs_mode=args.obs, action_preset=args.action_preset,
                    episodes=args.eval_episodes, max_steps=max_eval_steps,
                )
                agg = grid["aggregate"]["overall_success_rate"]
                print(
                    f"[Robustify @{transitions:,} ({dt:.1f}s, {transitions/dt:.0f} sps)] "
                    f"train_stars={train_stars} | nom_g={grid['nominal_greedy']['successes']}/{args.eval_episodes} | "
                    f"nom_s={grid['nominal_sampled']['successes']}/{args.eval_episodes} | "
                    f"n1%={grid['action_noise_1pct_greedy']['successes']}/{args.eval_episodes} | "
                    f"n2%={grid['action_noise_2pct_greedy']['successes']}/{args.eval_episodes} | "
                    f"delay={grid['start_delay_1_5_greedy']['successes']}/{args.eval_episodes} | "
                    f"agg={agg*100:.1f}%",
                    flush=True,
                )
                if agg >= best_agg:
                    best_agg = agg
                    best_state = {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()}
                next_eval += max(300_000, args.transitions // 4)

    agent.model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    after_grid = eval_robustness_grid(
        agent, args.level, args.variant, goal_pos,
        obs_mode=args.obs, action_preset=args.action_preset,
        episodes=args.eval_episodes, max_steps=max_eval_steps,
    )
    out_dir = ROOT / "runs" / args.study
    out_dir.mkdir(parents=True, exist_ok=True)
    robust_ckpt = out_dir / "robust_best.pt"
    ckpt_out = dict(ckpt)
    ckpt_out["model"] = best_state
    torch.save(ckpt_out, robust_ckpt)

    report = {
        "study": args.study,
        "level": args.level.name,
        "variant": args.variant,
        "obs_mode": args.obs,
        "action_preset": args.action_preset,
        "transitions": int(transitions),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "train_stars": int(train_stars),
        "train_noise": args.train_noise,
        "train_max_delay": args.train_max_delay,
        "bc_coef": args.bc_coef,
        "checkpoint_before": str(args.checkpoint),
        "checkpoint_after": str(robust_ckpt.relative_to(ROOT)),
        "before": before_grid,
        "after": after_grid,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote robustness report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
