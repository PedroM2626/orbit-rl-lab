"""Dense GPU Snapshot Reverse-Curriculum PPO (`mask_obs=True` + Calibrated Physics + DR) -> Live Dolphin.

Uses `GpuReverseCurriculum` anchored by a route-free `mario-rl explore` solution on the
Dolphin-calibrated Galaxy level (`jump_spin_drive` + `long_jump_drive` + `air_fall_max_speed`
+ `airborne_from_jump`) to train a pure closed-loop `train_sweet_pure_rl.Policy` (`hidden=512`,
`mask_obs=True`, 27 actions, `repeat=2`) from near-star (`stage = K-1`) all the way back to
full spawn (`stage = 0`), then evaluates strictly from full spawn (zero restores, zero search)
in BOTH the calibrated simulator and live patched `Dolphin.exe`.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from mario_rl.action_heads import compute_gae_truncated
from mario_rl.gpu import GpuBatchEnv
from mario_rl.gpu_explore import GpuReverseCurriculum
import train_sweet_pure_rl as T


def _featurize_gpu(raw: torch.Tensor, rays: torch.Tensor, max_steps: int, mask: bool = True) -> torch.Tensor:
    if mask:
        raw = raw.clone()
        raw[:, 14:17] = 0.0
        raw[:, 24:64] = 0.0
    seconds = (1.0 - raw[:, 17]) * max_steps / 30.0
    phase = [f(2.0 * math.pi * seconds / p) for p in T.PERIODS for f in (torch.sin, torch.cos)]
    return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), torch.stack(phase, 1), (seconds / 60.0)[:, None]], dim=1)


def _rotate_controls_torch(ctrl: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor) -> torch.Tensor:
    out = ctrl.clone()
    ax, ay = ctrl[:, 0], ctrl[:, 1]
    out[:, 0] = (ax * cos_y - ay * sin_y).clamp(-1.0, 1.0)
    out[:, 1] = (ax * sin_y + ay * cos_y).clamp(-1.0, 1.0)
    return out


@torch.no_grad()
def eval_full_start_gpu(
    pol: T.Policy,
    level: Path,
    variant: str,
    goal_t: torch.Tensor,
    max_steps: int,
    act_tbl: torch.Tensor,
    hold_tbl: torch.Tensor,
    rays_np: np.ndarray,
    *,
    seed: int = 1042,
    num_envs: int = 16,
    max_decisions: int = 2200,
    deterministic: bool = True,
    device: torch.device,
) -> dict:
    pol.eval()
    with GpuBatchEnv(level, num_envs, variant, seed) as env:
        env.reset(seed)
        rb = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
        start_d = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        best_d = start_d.clone()
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        wins = 0
        win_decs = []
        for st in range(max_decisions):
            env.sense_body(rays_np, 12.0, out=rb)
            obs = _featurize_gpu(env.observations, rb, max_steps, mask=True)
            logits, _ = pol(obs)
            if deterministic:
                a = logits.argmax(dim=-1)
            else:
                a = torch.distributions.Categorical(logits=logits).sample()
            first = act_tbl.index_select(0, a)
            held = hold_tbl.index_select(0, a)
            _, _, term, trunc, success, reached = env.step_autoreset(first, held, 2, seed=seed + st + 1)
            d = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
            best_d = torch.where(alive, torch.minimum(best_d, d), best_d)
            won = alive & term & (~trunc) & success
            if won.any().item():
                w_cnt = int(won.sum().item())
                wins += w_cnt
                win_decs.extend([st + 1] * w_cnt)
            alive &= ~(term | trunc)
            if not alive.any().item():
                break
        prog = start_d - best_d
    pol.train()
    return {
        "episodes": num_envs,
        "deterministic": deterministic,
        "wins": int(wins),
        "win_rate": round(wins / num_envs, 4),
        "mean_win_decisions": round(float(np.mean(win_decs)), 1) if win_decs else None,
        "mean_progress_m": round(float(prog.mean().item()), 2),
        "best_progress_m": round(float(prog.max().item()), 2),
        "closest_goal_m": round(float(best_d.min().item()), 2),
    }


def save_ckpt(pol: T.Policy, ckpt_path: Path, *, repeat: int = 2, domain_rand: bool = True) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {k: v.cpu() for k, v in pol.state_dict().items()},
            "mask_obs": True,
            "air_crouch_mask": True,
            "crouch_tap": False,
            "repeat": repeat,
            "domain_rand": domain_rand,
        },
        ckpt_path,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", choices=("sweet-sweet", "twisty", "center"), required=True)
    ap.add_argument("--level", type=Path, required=True)
    ap.add_argument("--variant", type=str, required=True)
    ap.add_argument("--route", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--num-anchors", type=int, default=36)
    ap.add_argument("--max-updates", type=int, default=1600)
    ap.add_argument("--polish-updates", type=int, default=120)
    ap.add_argument("--advance-rate", type=float, default=0.45)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--domain-rand", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--stage0-only", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.008)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-dolphin", action="store_true")
    ap.add_argument("--dolphin-dynamic-yaw", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    max_steps = json.loads(args.level.read_text(encoding="utf-8")).get("max_steps", 18000)
    goal_np = T.goal_position(args.level, args.variant)
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)

    T.MASK = True
    T.AIR_CROUCH_MASK = True
    act_tbl = torch.from_numpy(T.ACTIONS.astype(np.float32)).to(device)
    hold_tbl = torch.from_numpy(T.HOLD.astype(np.float32)).to(device)
    rays_np = T.RAYS.astype(np.float32)

    pol = T.Policy(T.FEATURE_DIM, len(T.ACTIONS), hidden=args.hidden).to(device)
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        pol.load_state_dict(ck["model"])
        print(f"  Resumed weights from {args.resume}", flush=True)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)

    num_envs, steps, repeat = args.num_envs, 32, 2
    b_obs = torch.empty((steps, num_envs, T.FEATURE_DIM), dtype=torch.float32, device=device)
    b_act = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    b_lp = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_val = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_term = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    b_trunc = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)

    yaw_rad = torch.zeros(num_envs, device=device)
    cos_y, sin_y = torch.cos(yaw_rad), torch.sin(yaw_rad)
    prev_a = torch.zeros(num_envs, dtype=torch.long, device=device)

    t0 = time.perf_counter()
    best_eval_score = (-1, -1.0)
    best_eval = None
    stage_log = []
    reached_spawn_upd = None

    print(f"=== REVERSE-CURRICULUM GPU PPO: {args.course} ({args.level.name}, anchors={args.num_anchors}, envs={num_envs}, DR={args.domain_rand}) ===")
    with GpuBatchEnv(args.level, num_envs, args.variant, args.seed) as env:
        cur = GpuReverseCurriculum(
            env,
            args.route,
            goal_t,
            num_anchors=args.num_anchors,
            reset_prob=0.82,
            advance_rate=args.advance_rate,
            min_stage_episodes=32,
            seed=args.seed,
        )
        print(f"  Built {len(cur.anchors)} anchors (stage {cur.stage} @ {cur.anchor_distances[-1]}m -> stage 0 @ {cur.anchor_distances[0]}m)")
        # Restore initial batch to stage K-1 so training starts near the star immediately!
        if args.stage0_only:
            cur.stage = 0
            cur.reset_prob = 0.0
            print("  --stage0-only: training 100% from full spawn (stage=0)", flush=True)
        else:
            cur.restore_done(torch.ones(num_envs, dtype=torch.bool, device=device))
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)
        ep_decs = torch.zeros(num_envs, dtype=torch.int32, device=device)
        total_route_steps = max(cur.anchor_steps[-1] + 80, 200)
        win_window: deque[int] = deque(maxlen=64)
        total_wins = 0

        for upd in range(1, args.max_updates + 1):
            # Mild DR when enabled (gentle enough not to stall reverse curriculum, strong enough for Dolphin robustness)
            dr_scale = 1.0 if args.domain_rand else 0.0
            for t in range(steps):
                env.sense_body(rays_np, 12.0, out=ray_buf)
                raw = env.observations
                if dr_scale > 0.0:
                    raw = raw.clone()
                    raw[:, 0:3] = raw[:, 0:3] + torch.randn_like(raw[:, 0:3]) * (0.025 / 50.0)
                    raw[:, 3:6] = raw[:, 3:6] + torch.randn_like(raw[:, 3:6]) * (0.06 / 20.0)
                obs = _featurize_gpu(raw, ray_buf, max_steps, mask=True)
                pol.update_stats(obs)
                b_obs[t] = obs

                with torch.no_grad():
                    logits, v = pol(obs)
                    lp_all = F.log_softmax(logits, dim=-1)
                    g = -torch.empty_like(lp_all).exponential_().clamp_min(1e-20).log()
                    a = (lp_all + g).argmax(dim=-1)
                    lp = lp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)

                a_exec = a
                if dr_scale > 0.0:
                    sticky = torch.rand(num_envs, device=device) < 0.03
                    a_exec = torch.where(sticky, prev_a, a)
                prev_a = a_exec

                first = act_tbl.index_select(0, a_exec)
                held = hold_tbl.index_select(0, a_exec)
                if dr_scale > 0.0:
                    first = _rotate_controls_torch(first, cos_y, sin_y)
                    held = _rotate_controls_torch(held, cos_y, sin_y)

                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, repeat, seed=args.seed + upd * steps + t + 1
                )
                ep_decs += 1
                # Per-stage decision budget so agents on near-star anchors don't stall for 18,000 ticks!
                rem_ticks = max(160, total_route_steps - cur.anchor_steps[cur.stage])
                stage_dec_limit = max(90, int(1.6 * rem_ticks / repeat)) if cur.stage > 0 else 2200
                stage_timeout = (ep_decs >= stage_dec_limit) & (~term) & (~trunc)
                trunc = trunc | stage_timeout
                ended = term | trunc
                win_m = term & (~trunc) & success
                total_wins += int(win_m.sum().item())

                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                shaped = rew + 0.25 * gain - dmg.float() + 40.0 * win_m.float() - 1.0 * (term & (~win_m)).float()

                if ended.any().item():
                    anchor_done = ended & cur.from_anchor
                    if anchor_done.any().item():
                        w_flags = win_m[anchor_done].cpu().tolist()
                        win_window.extend(1 if wf else 0 for wf in w_flags)
                    cur.record_outcomes(ended, win_m)
                    cur.restore_done(ended)
                    # For non-anchor stage timeouts, force reset cleanly
                    if stage_timeout.any().item():
                        non_anc_to = stage_timeout & (~cur.from_anchor)
                        if non_anc_to.any().item():
                            env.reset_done(non_anc_to, seed=args.seed + upd * steps + t + 77)
                    ep_decs = torch.where(ended, torch.zeros_like(ep_decs), ep_decs)
                    if dr_scale > 0.0:
                        new_yaw = (torch.rand(num_envs, device=device) * 2.0 - 1.0) * math.radians(4.5)
                        yaw_rad = torch.where(ended, new_yaw, yaw_rad)
                        cos_y, sin_y = torch.cos(yaw_rad), torch.sin(yaw_rad)

                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)

                b_act[t], b_lp[t], b_val[t], b_rew[t], b_term[t], b_trunc[t] = a, lp, v, shaped, term, trunc

            with torch.no_grad():
                env.sense_body(rays_np, 12.0, out=ray_buf)
                last_obs = _featurize_gpu(env.observations, ray_buf, max_steps, mask=True)
                _, last_v = pol(last_obs)
                next_v = torch.empty_like(b_val)
                next_v[:-1] = b_val[1:]
                next_v[-1] = last_v
                adv, ret = compute_gae_truncated(b_rew, b_val, next_v, b_term, b_trunc, gamma=0.995, lam=0.95)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            N = steps * num_envs
            f_obs = b_obs.reshape(N, T.FEATURE_DIM)
            f_act = b_act.reshape(N)
            f_lp = b_lp.reshape(N)
            f_adv = adv.reshape(N)
            f_ret = ret.reshape(N)

            for _ in range(4):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, 1024):
                    mb = perm[s : s + 1024]
                    logits, v = pol(f_obs[mb])
                    lp_all = F.log_softmax(logits, dim=-1)
                    lp = lp_all.gather(-1, f_act[mb].unsqueeze(-1)).squeeze(-1)
                    ent = -(lp_all.exp() * lp_all).sum(dim=-1)
                    ratio = (lp - f_lp[mb]).exp()
                    pg = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]).mean()
                    vf = 0.5 * (v - f_ret[mb]).square().mean()
                    loss = pg + 0.5 * vf - args.ent_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()

            # Check stage advancement using sliding window (last 64 anchor episodes)
            prev_stage = cur.stage
            if cur.stage > 0 and len(win_window) >= 32:
                rate = sum(win_window) / len(win_window)
                if rate >= cur.advance_rate:
                    cur.stage -= 1
                    cur.stage_episodes = 0
                    cur.stage_successes = 0
                    win_window.clear()
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  [upd={upd:4d} {elapsed:5.1f}s] ADVANCE stage {prev_stage} -> {cur.stage} "
                        f"(dist={cur.anchor_distances[cur.stage]:.1f}m, win_rate={rate:.2f}, total_wins={total_wins})",
                        flush=True,
                    )
                    stage_log.append({"upd": upd, "stage": cur.stage, "dist_m": cur.anchor_distances[cur.stage], "elapsed_s": round(elapsed, 1)})
                    if cur.stage == 0 and reached_spawn_upd is None:
                        reached_spawn_upd = upd

            if upd % 80 == 0 or (reached_spawn_upd is not None and (upd - reached_spawn_upd) in (0, 40, 80, args.polish_updates)):
                ev_det = eval_full_start_gpu(pol, args.level, args.variant, goal_t, max_steps, act_tbl, hold_tbl, rays_np, seed=args.seed + 1000, deterministic=True, device=device)
                ev_sto = eval_full_start_gpu(pol, args.level, args.variant, goal_t, max_steps, act_tbl, hold_tbl, rays_np, seed=args.seed + 1000, deterministic=False, device=device)
                elapsed = time.perf_counter() - t0
                ctrl_m = upd * num_envs * steps * repeat / 1e6
                wr_str = f"{sum(win_window)}/{len(win_window)}"
                print(
                    f"  [upd={upd:4d} {ctrl_m:5.2f}M {elapsed:5.1f}s] stage={cur.stage:2d} ({cur.anchor_distances[cur.stage]:5.1f}m) "
                    f"win64={wr_str} wins={total_wins} | FULL-START det={ev_det['wins']}/16 ({ev_det['mean_progress_m']:.1f}m) "
                    f"sto={ev_sto['wins']}/16 ({ev_sto['mean_progress_m']:.1f}m)",
                    flush=True,
                )
                score = (ev_det["wins"] + ev_sto["wins"], ev_det["mean_progress_m"] + ev_sto["mean_progress_m"])
                if score > best_eval_score:
                    best_eval_score = score
                    best_eval = {"upd": upd, "det": ev_det, "stoch": ev_sto}
                    save_ckpt(pol, args.ckpt, repeat=repeat, domain_rand=args.domain_rand)
                if ev_det["wins"] >= 14 and ev_sto["wins"] >= 10:
                    print(f"  >>> EARLY STOP: Full-start completion solved ({ev_det['wins']}/16 det, {ev_sto['wins']}/16 stoch)!", flush=True)
                    break

            if reached_spawn_upd is not None and upd >= reached_spawn_upd + args.polish_updates:
                break

    total_s = time.perf_counter() - t0
    if not args.ckpt.is_file():
        save_ckpt(pol, args.ckpt, repeat=repeat, domain_rand=args.domain_rand)

    live_dolphin = None
    if args.eval_dolphin:
        print(f"\n=== LIVE DOLPHIN EVALUATION ({args.course}) ===")
        dl_out = args.ckpt.with_suffix(".dolphin_live.json")
        lvl_map = {
            "sweet-sweet": "sweet_sweet_original.json",
            "twisty": "twisty_trials_original.json",
            "center": "center_of_the_universe_original.json",
        }
        orig_lvl = ROOT / "levels" / lvl_map[args.course]
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "dolphin_closed_loop.py"),
            "--course", args.course,
            "--checkpoint", str(args.ckpt),
            "--level", str(orig_lvl),
            "--output", str(dl_out),
            "--max-decisions", "2200",
            "--pwm-analog",
            "--calibrated-galaxy-air",
        ]
        if args.dolphin_dynamic_yaw:
            cmd.append("--dynamic-camera-yaw")
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=360)
        if p.returncode == 0 and dl_out.is_file():
            d = json.loads(dl_out.read_text(encoding="utf-8"))
            rows = d.get("rows", [])
            live_dolphin = {
                "decisions_survived": len(rows),
                "end": d.get("end"),
                "completed_star": bool(d.get("end", {}).get("reason") == "complete"),
                "start_goal_distance_m": d.get("start_goal_distance_m"),
                "best_goal_distance_m": d.get("best_goal_distance_m"),
                "max_progress_m": d.get("max_progress_m"),
                "mean_sim_vs_game_err_m": d.get("mean_sim_vs_game_err_m"),
                "final_camera_yaw_deg": d.get("final_camera_yaw_deg"),
                "yaw_tracker_updates": d.get("yaw_tracker_updates", 0),
                "wall_seconds": round(float(d.get("wall_seconds", 0.0)), 2),
            }
            print(f"  LIVE DOLPHIN ({args.course}): {live_dolphin}")
        else:
            live_dolphin = {"error": f"rc={p.returncode} {p.stderr[-300:]}"}
            print(f"  LIVE DOLPHIN ERROR: {live_dolphin}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "course": args.course,
        "level": str(args.level),
        "variant": args.variant,
        "domain_rand": bool(args.domain_rand),
        "num_anchors": args.num_anchors,
        "final_stage": int(cur.stage),
        "reached_spawn_upd": reached_spawn_upd,
        "total_train_wins": int(total_wins),
        "elapsed_s": round(total_s, 2),
        "best_full_start_eval": best_eval,
        "stage_log": stage_log,
        "live_dolphin": live_dolphin,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
