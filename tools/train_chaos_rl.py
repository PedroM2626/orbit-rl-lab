"""Pure-RL Egocentric PPO trainer for Luigi's Purple Coin Chaos (SMG2)
and zero-shot transfer evaluation to Luigi's Purple Coins (SMG1).

Zero human route, zero privileged global coordinates (`obs[:, 0:3]` excluded).
Uses:
  - Native Rust BatchEnv 64-dim observation (velocity, up, facing, grounded,
    health, remaining time, relative Star vector, and 4 nearest uncollected
    purple coins in the local tangent frame).
  - Native Rust BatchEnv.sense 20-ray egocentric LiDAR (8 horizontal + 8 at
    45° downward + 4 at 70° downward to detect solid tiles vs vanished gaps).
  - Compact 18-action platformer preset (8-way run, 8-way jump+run, spin, idle)
    with `action_repeat=4` (rising-edge jump on substep 0, 4x faster sim sps,
    4x longer decision horizon per rollout).
  - Natural dense reward: +3.0 per purple coin, +100.0 for Star, potential-based
    approach shaping to nearest uncollected purple coin (switching to Star at
    100 coins), balanced -1.5 death penalty.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv


def _build_action26() -> np.ndarray:
    """26 crisp actions: [move_x, move_z, jump, crouch, spin]."""
    acts = [[0.0, 0.0, 0.0, 0.0, 0.0]]  # 0: idle
    acts.append([0.0, 0.0, 0.0, 0.0, 1.0])  # 1: spin in place
    dirs = []
    for k in range(8):
        ang = k * (math.pi / 4.0)
        dirs.append((math.sin(ang), math.cos(ang)))
    for dx, dz in dirs:
        acts.append([dx, dz, 0.0, 0.0, 0.0])  # 2..9: 8-way run
    for dx, dz in dirs:
        acts.append([dx, dz, 1.0, 0.0, 0.0])  # 10..17: 8-way jump+run
    for dx, dz in dirs:
        acts.append([dx, dz, 0.0, 0.0, 1.0])  # 18..25: 8-way spin+run (air-spin recovery!)
    return np.asarray(acts, dtype=np.float32)


ACTION18 = _build_action26()  # (26, 5)
# Hold version for substeps 1..repeat-1 (clears jump rising edge & spin pulse)
ACTION18_HOLD = ACTION18.copy()
ACTION18_HOLD[:, 2] = 0.0
ACTION18_HOLD[:, 4] = 0.0


def _build_combined_rays() -> np.ndarray:
    dirs = []
    for k in range(8):
        yaw = k * (math.pi / 4.0)
        dirs.append([math.sin(yaw), 0.0, math.cos(yaw)])
    pr45 = math.radians(45.0)
    for k in range(8):
        yaw = k * (math.pi / 4.0)
        dirs.append([math.cos(pr45) * math.sin(yaw), -math.sin(pr45), math.cos(pr45) * math.cos(yaw)])
    pr70 = math.radians(70.0)
    for k in range(4):
        yaw = k * (math.pi / 2.0)
        dirs.append([math.cos(pr70) * math.sin(yaw), -math.sin(pr70), math.cos(pr70) * math.cos(yaw)])
    return np.asarray(dirs, dtype=np.float32)


COMBINED_RAYS = _build_combined_rays()  # (20, 3)


def build_egocentric_obs(
    env: BatchEnv,
    raw_obs: np.ndarray,
    prev_act: np.ndarray,
    sense_buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = raw_obs.shape[0]
    env.sense(directions=COMBINED_RAYS, max_distance=12.0, out=sense_buf)
    rays_all = np.clip(sense_buf / 12.0, 0.0, 1.0)

    vel = raw_obs[:, 3:6]
    up = raw_obs[:, 6:9]
    facing = raw_obs[:, 9:12]
    grounded = raw_obs[:, 12:13]
    health = raw_obs[:, 13:14]
    time_rem = raw_obs[:, 17:18]
    star_rel = raw_obs[:, 18:22]

    coins_raw = raw_obs[:, 24:44].reshape(n, 4, 5)
    c_vec_m = coins_raw[:, :, 0:3] * 50.0
    c_kind = coins_raw[:, :, 3:4]
    c_valid = (c_kind > 0.05).astype(np.float32)
    c_dist_m = np.linalg.norm(c_vec_m, axis=2, keepdims=True)
    c_unit = (c_vec_m / np.maximum(c_dist_m, 0.05)) * c_valid
    c_clip5 = np.clip(c_vec_m / 5.0, -1.0, 1.0) * c_valid
    c_logd = (np.log1p(c_dist_m) / 4.0) * c_valid

    has_coins = c_valid[:, 0, 0] > 0.5
    star_vec_m = star_rel[:, 0:3] * 50.0
    star_dist_m = np.linalg.norm(star_vec_m, axis=1)
    coin0_dist_m = c_dist_m[:, 0, 0]
    target_dist_m = np.where(has_coins, coin0_dist_m, star_dist_m).astype(np.float32)

    active_vec_m = np.where(has_coins[:, None], c_vec_m[:, 0, :], star_vec_m)
    active_unit = active_vec_m / np.maximum(target_dist_m[:, None], 0.05)
    active_clip5 = np.clip(active_vec_m / 5.0, -1.0, 1.0)
    active_logd = (np.log1p(target_dist_m) / 4.0)[:, None]
    has_coins_f = has_coins.astype(np.float32)[:, None]

    ego = np.concatenate(
        [
            vel,
            facing,
            grounded,
            health,
            time_rem,
            has_coins_f,
            active_unit,
            active_clip5,
            active_logd,
            star_rel,
            c_unit.reshape(n, 12),
            c_clip5.reshape(n, 12),
            c_logd.reshape(n, 4),
            c_valid.reshape(n, 4),
            rays_all,
            prev_act,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    return ego, target_dist_m, has_coins


class EgocentricMLPAgent(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(obs)
        return self.actor(z), self.critic(z).squeeze(-1)


@torch.no_grad()
def evaluate_policy(
    agent: EgocentricMLPAgent,
    level_path: str,
    variant: str,
    action_repeat: int,
    device: torch.device,
    episodes: int = 16,
    greedy: bool = True,
    seed: int = 1000,
    record_best_traj: Path | None = None,
) -> dict:
    agent.eval()
    env = BatchEnv(level_path, variant=variant, num_envs=episodes, seed=seed)
    raw_obs, _ = env.reset(seed=seed)
    sense_buf = np.empty((episodes, COMBINED_RAYS.shape[0]), dtype=np.float32)
    prev_act = np.zeros((episodes, 5), dtype=np.float32)

    done = np.zeros(episodes, dtype=bool)
    succeeded = np.zeros(episodes, dtype=bool)
    ep_steps = np.zeros(episodes, dtype=np.int32)
    ep_purp = np.zeros(episodes, dtype=np.int32)
    ep_hp = np.zeros(episodes, dtype=np.int32)
    ep_deaths = np.zeros(episodes, dtype=np.int32)
    traj_vecs: list[list[list[float]]] = [[] for _ in range(episodes)]

    max_decisions = 5600 // action_repeat + 2
    for _ in range(max_decisions):
        if done.all():
            break
        ego, _, _ = build_egocentric_obs(env, raw_obs, prev_act, sense_buf)
        logits, _ = agent(torch.from_numpy(ego).to(device))
        if greedy:
            act_idx = logits.argmax(dim=-1).cpu().numpy()
        else:
            act_idx = Categorical(logits=logits).sample().cpu().numpy()
        act_first = ACTION18[act_idx]
        act_hold = ACTION18_HOLD[act_idx]
        for rep in range(action_repeat):
            act_vec = act_first if rep == 0 else act_hold
            raw_obs, _, term, trunc, _ = env.step(act_vec)
            for i in range(episodes):
                if not done[i]:
                    ep_steps[i] += 1
                    if record_best_traj is not None:
                        traj_vecs[i].append([float(v) for v in act_vec[i]])
                    if term[i] or trunc[i]:
                        done[i] = True
                        st = env.state(i)
                        succeeded[i] = bool(st.get("success") or st.get("goal_reached"))
                        ep_purp[i] = int(st.get("purple_coins", 0))
                        ep_hp[i] = int(st.get("health", 0))
                        ep_deaths[i] = int(st.get("deaths", 0))
            if done.all():
                break
        prev_act = act_first.copy()

    for i in range(episodes):
        if not done[i]:
            st = env.state(i)
            succeeded[i] = bool(st.get("success") or st.get("goal_reached"))
            ep_purp[i] = int(st.get("purple_coins", 0))
            ep_hp[i] = int(st.get("health", 0))
            ep_deaths[i] = int(st.get("deaths", 0))

    env.close()

    if record_best_traj is not None:
        best_i = max(
            range(episodes),
            key=lambda i: (int(succeeded[i]), int(ep_purp[i]), -int(ep_steps[i])),
        )
        record_best_traj.parent.mkdir(parents=True, exist_ok=True)
        record_best_traj.write_text(
            json.dumps(
                {
                    "root_seed": seed + best_i,
                    "episode_index": best_i,
                    "steps": len(traj_vecs[best_i]),
                    "purple_coins": int(ep_purp[best_i]),
                    "success": bool(succeeded[best_i]),
                    "action_vectors": traj_vecs[best_i],
                }
            ),
            encoding="utf-8",
        )

    return {
        "level": Path(level_path).name,
        "variant": variant,
        "mode": "greedy" if greedy else "sampled",
        "episodes": episodes,
        "successes": int(succeeded.sum()),
        "success_rate": round(float(succeeded.mean()), 4),
        "mean_purple_coins": round(float(ep_purp.mean()), 2),
        "max_purple_coins": int(ep_purp.max()),
        "min_purple_coins": int(ep_purp.min()),
        "mean_steps": round(float(ep_steps.mean()), 1),
        "mean_hp": round(float(ep_hp.mean()), 2),
        "total_deaths": int(ep_deaths.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="levels/luigis_purple_coin_chaos_original.json")
    ap.add_argument("--variant", default="scenario_2")
    ap.add_argument("--transfer-level", default="levels/luigis_purple_coins_original.json")
    ap.add_argument("--transfer-variant", default="scenario_5")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--action-repeat", type=int, default=4)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.012)
    ap.add_argument("--ent-coef-end", type=float, default=0.002)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--approach-coef", type=float, default=0.45)
    ap.add_argument("--coin-bonus", type=float, default=3.0)
    ap.add_argument("--death-penalty", type=float, default=3.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--resume", default=None, help="Optional checkpoint .pt to resume weights from")
    ap.add_argument("--early-stop-stars", type=int, default=16, help="Stop early if greedy eval reaches this many stars")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run-dir", default="runs/chaos_egocentric_ppo")
    ap.add_argument("--report", default="benchmarks/chaos_egocentric_ppo_20261208.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    num_actions = ACTION18.shape[0]
    n_envs = args.num_envs
    t_steps = args.rollout_steps
    rep_n = args.action_repeat

    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(args.level, args.variant, n_envs, args.seed, gpu=True)
    else:
        env = BatchEnv(args.level, variant=args.variant, num_envs=n_envs, seed=args.seed)
    raw_obs, _ = env.reset(seed=args.seed)
    sense_buf = np.empty((n_envs, COMBINED_RAYS.shape[0]), dtype=np.float32)
    prev_act = np.zeros((n_envs, 5), dtype=np.float32)

    ego, prev_dist, prev_has_coins = build_egocentric_obs(
        env, raw_obs, prev_act, sense_buf
    )
    obs_dim = ego.shape[1]

    agent = EgocentricMLPAgent(obs_dim, num_actions, hidden_dim=args.hidden_dim).to(device)
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        agent.load_state_dict(r_ckpt["state_dict"])
        print(f"[Chaos Egocentric PPO] Resumed weights from {args.resume} (prev upd={r_ckpt.get('update')}, prev sim_steps={r_ckpt.get('sim_steps')})", flush=True)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    ep_coins_est = np.zeros(n_envs, dtype=np.int32)
    obs_buf = torch.zeros((t_steps, n_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((t_steps, n_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    total_sim_steps = 0
    best_score = (-1, -1.0)
    history = []
    train_stars = 0
    best_train_coins = 0
    recent_ep_coins: list[int] = []
    reset_seed = args.seed + 1
    prev_done = np.zeros(n_envs, dtype=np.float32)

    print(
        f"[Chaos Egocentric PPO] level={args.level} variant={args.variant} | "
        f"obs_dim={obs_dim} actions={num_actions} rep={rep_n} envs={n_envs} T={t_steps} "
        f"updates={args.updates} ({args.updates * n_envs * t_steps * rep_n:,} sim_steps) device={device}",
        flush=True,
    )

    for upd in range(1, args.updates + 1):
        frac = 1.0 - (upd - 1) / max(args.updates, 1)
        lr_now = args.lr * (0.1 + 0.9 * frac)
        ent_now = args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        agent.eval()
        for t in range(t_steps):
            done_buf[t] = torch.from_numpy(prev_done).to(device)
            ego_t = torch.from_numpy(ego).to(device)
            obs_buf[t] = ego_t
            with torch.no_grad():
                logits, val = agent(ego_t)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            act_np = act.cpu().numpy()
            act_first = ACTION18[act_np]
            act_hold = ACTION18_HOLD[act_np]

            coins_this = np.zeros(n_envs, dtype=np.int32)
            star_this = np.zeros(n_envs, dtype=bool)
            dead_this = np.zeros(n_envs, dtype=bool)
            done_this = np.zeros(n_envs, dtype=bool)
            dmg_this = np.zeros(n_envs, dtype=np.float32)

            for rep in range(rep_n):
                act_vec = act_first if rep == 0 else act_hold
                raw_obs, nat_rew, term, trunc, _ = env.step(act_vec)
                total_sim_steps += n_envs
                active = ~done_this
                g_star = active & (nat_rew >= 25.0)
                g_coin = active & (nat_rew >= 0.05) & (nat_rew < 25.0)
                g_dmg = active & (nat_rew <= -0.5) & (~term)
                g_dead = active & term & (~g_star)
                coins_this += g_coin.astype(np.int32)
                star_this |= g_star
                dead_this |= g_dead
                dmg_this += np.where(g_dmg, -0.5, 0.0)
                done_this |= (term | trunc)

            if star_this.any():
                train_stars += int(star_this.sum())
            ep_coins_est += coins_this

            next_ego, cur_dist, cur_has_coins = build_egocentric_obs(
                env, raw_obs, act_first, sense_buf
            )

            delta_d = np.clip(prev_dist - cur_dist, -2.5, 2.5)
            valid_approach = (coins_this == 0) & (~done_this) & (prev_has_coins == cur_has_coins)
            r_approach = np.where(valid_approach, args.approach_coef * delta_d, 0.0)
            r_coin = coins_this.astype(np.float32) * args.coin_bonus
            r_star = np.where(star_this, 100.0, 0.0)
            r_death = np.where(dead_this, -args.death_penalty, 0.0)
            shaped_rew = r_coin + r_star + r_approach + r_death + dmg_this

            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = torch.from_numpy(shaped_rew.astype(np.float32)).to(device)

            if done_this.any():
                for idx in np.flatnonzero(done_this):
                    c_cnt = int(ep_coins_est[idx])
                    recent_ep_coins.append(c_cnt)
                    if c_cnt > best_train_coins:
                        best_train_coins = c_cnt
                if len(recent_ep_coins) > 256:
                    recent_ep_coins = recent_ep_coins[-256:]
                ep_coins_est[done_this] = 0
                raw_obs, _ = env.reset_done(done_this, seed=reset_seed)
                reset_seed += 1
                act_first_copy = act_first.copy()
                act_first_copy[done_this] = 0.0
                next_ego, cur_dist, cur_has_coins = build_egocentric_obs(
                    env, raw_obs, act_first_copy, sense_buf
                )
                prev_act = act_first_copy
            else:
                prev_act = act_first

            ego = next_ego
            prev_dist = cur_dist
            prev_has_coins = cur_has_coins
            prev_done = done_this.astype(np.float32)

        with torch.no_grad():
            _, next_val = agent(torch.from_numpy(ego).to(device))

        adv = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(n_envs, device=device)
        next_nonterm = torch.from_numpy(1.0 - prev_done).to(device)
        for t in reversed(range(t_steps)):
            if t == t_steps - 1:
                nt = next_nonterm
                nv = next_val
            else:
                nt = 1.0 - done_buf[t + 1]
                nv = val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * nv * nt - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, obs_dim)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_n = b_obs.shape[0]
        mb_size = b_n // args.minibatches

        agent.train()
        ent_val = 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(b_n, device=device)
            for start in range(0, b_n, mb_size):
                mb = perm[start : start + mb_size]
                logits, new_val = agent(b_obs[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb])
                ent = dist.entropy()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                ratio = (new_logp - b_logp[mb]).exp()
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss + 0.5 * v_loss - ent_now * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
                ent_val = float(ent_loss.item())

        if upd % 25 == 0 or upd == 1 or upd == args.updates:
            dt = time.perf_counter() - t0
            sps = total_sim_steps / max(dt, 1e-6)
            mean_c = float(np.mean(recent_ep_coins)) if recent_ep_coins else 0.0
            print(
                f"[upd {upd:4d}/{args.updates}] sim_steps={total_sim_steps:10,d} ({dt:5.1f}s, {sps:7.0f} sps) | "
                f"mean_ep_coins={mean_c:5.1f} best_train_coins={best_train_coins:3d} "
                f"train_stars={train_stars} ent={ent_val:.2f}",
                flush=True,
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            ev_g = evaluate_policy(
                agent, args.level, args.variant, rep_n, device, episodes=16, greedy=True, seed=1000
            )
            ev_s = evaluate_policy(
                agent, args.level, args.variant, rep_n, device, episodes=16, greedy=False, seed=2000
            )
            print(
                f"  >>> EVAL upd={upd}: greedy={ev_g['successes']}/16 (coins mean={ev_g['mean_purple_coins']}, max={ev_g['max_purple_coins']}) | "
                f"sampled={ev_s['successes']}/16 (coins mean={ev_s['mean_purple_coins']}, max={ev_s['max_purple_coins']})",
                flush=True,
            )
            history.append({"update": upd, "sim_steps": total_sim_steps, "greedy": ev_g, "sampled": ev_s})
            score = (ev_g["successes"] + ev_s["successes"], ev_g["mean_purple_coins"] + ev_s["mean_purple_coins"])
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "state_dict": agent.state_dict(),
                        "obs_dim": obs_dim,
                        "num_actions": num_actions,
                        "hidden_dim": args.hidden_dim,
                        "action_repeat": rep_n,
                        "update": upd,
                        "sim_steps": total_sim_steps,
                    },
                    run_dir / "best.pt",
                )
            if args.early_stop_stars > 0 and ev_g["successes"] >= args.early_stop_stars:
                print(f"  >>> EARLY STOP: reached {ev_g['successes']}/16 greedy stars at upd={upd}!", flush=True)
                break

    torch.save(
        {
            "state_dict": agent.state_dict(),
            "obs_dim": obs_dim,
            "num_actions": num_actions,
            "hidden_dim": args.hidden_dim,
            "action_repeat": rep_n,
            "update": upd,
            "sim_steps": total_sim_steps,
        },
        run_dir / "final.pt",
    )
    env.close()

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    agent.load_state_dict(ckpt["state_dict"])
    final_chaos_g = evaluate_policy(
        agent,
        args.level,
        args.variant,
        rep_n,
        device,
        episodes=16,
        greedy=True,
        seed=3000,
        record_best_traj=run_dir / "best_chaos_greedy.json",
    )
    final_chaos_s = evaluate_policy(
        agent,
        args.level,
        args.variant,
        rep_n,
        device,
        episodes=16,
        greedy=False,
        seed=4000,
        record_best_traj=run_dir / "best_chaos_sampled.json",
    )
    transfer_smg1_g = evaluate_policy(
        agent,
        args.transfer_level,
        args.transfer_variant,
        rep_n,
        device,
        episodes=16,
        greedy=True,
        seed=5000,
        record_best_traj=run_dir / "best_smg1_transfer_greedy.json",
    )
    transfer_smg1_s = evaluate_policy(
        agent,
        args.transfer_level,
        args.transfer_variant,
        rep_n,
        device,
        episodes=16,
        greedy=False,
        seed=6000,
        record_best_traj=run_dir / "best_smg1_transfer_sampled.json",
    )

    dt = time.perf_counter() - t0
    report = {
        "algorithm": "egocentric_mlp_ppo_action26_rep4_up_invariant",
        "obs_dim": obs_dim,
        "action_repeat": rep_n,
        "train_level": Path(args.level).name,
        "train_variant": args.variant,
        "transfer_level": Path(args.transfer_level).name,
        "transfer_variant": args.transfer_variant,
        "num_envs": n_envs,
        "sim_steps": total_sim_steps,
        "wall_seconds": round(dt, 2),
        "sps": round(total_sim_steps / max(dt, 1e-6), 1),
        "train_stars": train_stars,
        "best_train_coins": best_train_coins,
        "best_checkpoint_update": int(ckpt["update"]),
        "final_chaos_greedy": final_chaos_g,
        "final_chaos_sampled": final_chaos_s,
        "transfer_smg1_greedy": transfer_smg1_g,
        "transfer_smg1_sampled": transfer_smg1_s,
        "history": history,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL REPORT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
