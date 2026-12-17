"""Option 4: Live Dolphin Closed-Loop Sim-to-Real Transfer with Domain Randomization + Sigma-Delta PWM.

Trains two matched GPU PPO policies (`sun.Policy` + `sun.Featurizer`, 1,048,576 controls each)
on genuine SMG1 `levels/sweet_sweet_original.json`:
  1. `nominal_ppo`: standard simulator training (no domain randomization)
  2. `dr_ppo`:      Domain-Randomized training (per-episode stick yaw jitter U[-10 deg, +10 deg],
                    observation position/velocity noise matching Dolphin RAM telemetry, and
                    10% sticky-action latency jitter)

Then evaluates both checkpoints in:
  - Simulator (nominal & -4.63 deg yaw-perturbed unseen seeds)
  - Live patched `Dolphin.exe` on genuine `Super Mario Galaxy (USA)` + `RMGE01.s01`
    (`BeltConveyerExGalaxy`) under both `digital_8way` and `--pwm-analog --camera-yaw-deg -4.63`.
"""

from __future__ import annotations

import argparse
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
import train_sweet_pure_rl as sun


def _featurize_gpu(raw: torch.Tensor, rays: torch.Tensor, max_steps: int, mask: bool = True) -> torch.Tensor:
    if mask:
        raw = raw.clone()
        raw[:, 14:17] = 0.0
        raw[:, 24:64] = 0.0
    seconds = (1.0 - raw[:, 17]) * max_steps / 30.0
    phase = [f(2.0 * math.pi * seconds / p) for p in sun.PERIODS for f in (torch.sin, torch.cos)]
    return torch.cat([raw, (rays / 12.0).clamp(0.0, 1.0), torch.stack(phase, 1), (seconds / 60.0)[:, None]], dim=1)


def _rotate_controls_torch(ctrl: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor) -> torch.Tensor:
    out = ctrl.clone()
    ax = ctrl[:, 0]
    ay = ctrl[:, 1]
    out[:, 0] = (ax * cos_y - ay * sin_y).clamp(-1.0, 1.0)
    out[:, 1] = (ax * sin_y + ay * cos_y).clamp(-1.0, 1.0)
    return out


def train_sweet_policy(
    level: Path,
    *,
    domain_rand: bool,
    seed: int,
    updates: int,
    device: torch.device,
    ckpt_path: Path,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_envs, steps, repeat = 128, 32, 2
    max_steps = json.loads(level.read_text(encoding="utf-8")).get("max_steps", 18000)
    goal_np = sun.goal_position(level, "")
    goal_t = torch.tensor(goal_np, dtype=torch.float32, device=device)

    sun.MASK = True
    sun.AIR_CROUCH_MASK = True
    act_tbl = torch.from_numpy(sun.ACTIONS.astype(np.float32)).to(device)
    hold_tbl = torch.from_numpy(sun.HOLD.astype(np.float32)).to(device)

    pol = sun.Policy(sun.FEATURE_DIM, len(sun.ACTIONS), hidden=256).to(device)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4, eps=1e-5)

    b_obs = torch.empty((steps, num_envs, sun.FEATURE_DIM), dtype=torch.float32, device=device)
    b_act = torch.empty((steps, num_envs), dtype=torch.long, device=device)
    b_lp = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_val = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.empty((steps, num_envs), dtype=torch.float32, device=device)
    b_term = torch.empty((steps, num_envs), dtype=torch.bool, device=device)
    b_trunc = torch.empty((steps, num_envs), dtype=torch.bool, device=device)

    rays_np = sun.RAYS.astype(np.float32)
    ray_buf = torch.empty((num_envs, len(rays_np)), dtype=torch.float32, device=device)
    feat = sun.Featurizer(num_envs, max_steps)

    yaw_rad = torch.zeros(num_envs, device=device)
    cos_y, sin_y = torch.cos(yaw_rad), torch.sin(yaw_rad)
    prev_a = torch.zeros(num_envs, dtype=torch.long, device=device)

    with GpuBatchEnv(level, num_envs, "", seed) as env:
        env.reset(seed)
        best_dist = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
        prev_hp = torch.round(env.observations[:, 13] * 8.0)

        for upd in range(updates):
            dr_scale = min(1.0, upd / max(1, int(0.4 * updates))) if domain_rand else 0.0
            for t in range(steps):
                env.sense_body(rays_np, 12.0, out=ray_buf)
                raw = env.observations
                if domain_rand and dr_scale > 0.0:
                    raw = raw.clone()
                    raw[:, 0:3] = raw[:, 0:3] + torch.randn_like(raw[:, 0:3]) * (0.03 * dr_scale / 50.0)
                    raw[:, 3:6] = raw[:, 3:6] + torch.randn_like(raw[:, 3:6]) * (0.08 * dr_scale / 20.0)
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
                if domain_rand and dr_scale > 0.0:
                    sticky = torch.rand(num_envs, device=device) < (0.05 * dr_scale)
                    a_exec = torch.where(sticky, prev_a, a)
                prev_a = a_exec

                first = act_tbl.index_select(0, a_exec)
                held = hold_tbl.index_select(0, a_exec)
                if domain_rand and dr_scale > 0.0:
                    first = _rotate_controls_torch(first, cos_y, sin_y)
                    held = _rotate_controls_torch(held, cos_y, sin_y)

                _, rew, term, trunc, success, reached = env.step_autoreset(
                    first, held, repeat, seed=seed + upd * steps + t + 1
                )
                ended = term | trunc
                dist = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                grounded = (~ended) & (reached[:, 12] > 0.5)
                gain = torch.where(grounded, (best_dist - dist).clamp(0.0, 4.0), torch.zeros_like(dist))
                cur_hp = torch.round(reached[:, 13] * 8.0)
                dmg = (~ended) & (cur_hp < prev_hp)
                win_m = term & (~trunc) & success
                shaped = rew + 0.25 * gain - dmg.float() + 20.0 * win_m.float()

                landed = torch.where(grounded, torch.minimum(best_dist, dist), best_dist)
                best_dist = torch.where(ended, torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1), landed)
                prev_hp = torch.where(ended, torch.round(env.observations[:, 13] * 8.0), cur_hp)
                if domain_rand and ended.any():
                    new_yaw = (torch.rand(num_envs, device=device) * 2.0 - 1.0) * math.radians(6.0 * dr_scale)
                    yaw_rad = torch.where(ended, new_yaw, yaw_rad)
                    cos_y, sin_y = torch.cos(yaw_rad), torch.sin(yaw_rad)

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
            f_obs = b_obs.reshape(N, sun.FEATURE_DIM)
            f_act = b_act.reshape(N)
            f_lp = b_lp.reshape(N)
            f_adv = adv.reshape(N)
            f_ret = ret.reshape(N)

            for _ in range(4):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, 512):
                    mb = perm[s : s + 512]
                    logits, v = pol(f_obs[mb])
                    lp_all = F.log_softmax(logits, dim=-1)
                    lp = lp_all.gather(-1, f_act[mb].unsqueeze(-1)).squeeze(-1)
                    ent = -(lp_all.exp() * lp_all).sum(dim=-1)
                    ratio = (lp - f_lp[mb]).exp()
                    pg = -torch.minimum(ratio * f_adv[mb], ratio.clamp(0.8, 1.2) * f_adv[mb]).mean()
                    vf = 0.5 * (v - f_ret[mb]).square().mean()
                    loss = pg + 0.5 * vf - 0.01 * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()

    train_s = time.perf_counter() - t0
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

    # Simulator eval (nominal & yaw=-4.63 deg)
    pol.eval()
    sim_eval = {}
    for tag, yaw_deg in [("sim_nominal", 0.0), ("sim_yaw_neg4.63", -4.63)]:
        cy = torch.full((16,), math.cos(math.radians(yaw_deg)), device=device)
        sy = torch.full((16,), math.sin(math.radians(yaw_deg)), device=device)
        with GpuBatchEnv(level, 16, "", seed + 1000) as env:
            env.reset(seed + 1000)
            rb = torch.empty((16, len(rays_np)), dtype=torch.float32, device=device)
            start_d = torch.linalg.vector_norm(env.observations[:, :3] * 50.0 - goal_t, dim=-1)
            best_d = start_d.clone()
            alive = torch.ones(16, dtype=torch.bool, device=device)
            for st in range(300):
                env.sense_body(rays_np, 12.0, out=rb)
                obs = _featurize_gpu(env.observations, rb, max_steps, mask=True)
                with torch.no_grad():
                    logits, _ = pol(obs)
                    a = logits.argmax(dim=-1)
                first = _rotate_controls_torch(act_tbl.index_select(0, a), cy, sy)
                held = _rotate_controls_torch(hold_tbl.index_select(0, a), cy, sy)
                _, _, term, trunc, _, reached = env.step_autoreset(first, held, repeat, seed=seed + 1000 + st + 1)
                d = torch.linalg.vector_norm(reached[:, :3] * 50.0 - goal_t, dim=-1)
                best_d = torch.where(alive, torch.minimum(best_d, d), best_d)
                alive &= ~(term | trunc)
                if not alive.any():
                    break
            prog = start_d - best_d
            sim_eval[tag] = {
                "mean_progress_m": round(float(prog.mean().item()), 3),
                "max_progress_m": round(float(prog.max().item()), 3),
            }

    return {
        "domain_rand": domain_rand,
        "controls": int(updates * num_envs * steps * repeat),
        "train_wall_s": round(train_s, 2),
        "sim_eval": sim_eval,
    }


def run_live_dolphin_trial(
    ckpt: Path,
    level: Path,
    out_json: Path,
    *,
    pwm_analog: bool,
    camera_yaw_deg: float,
    max_decisions: int = 200,
) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "dolphin_closed_loop.py"),
        "--checkpoint", str(ckpt),
        "--level", str(level),
        "--output", str(out_json),
        "--max-decisions", str(max_decisions),
        "--camera-yaw-deg", str(camera_yaw_deg),
    ]
    if pwm_analog:
        cmd.append("--pwm-analog")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != 0 or not out_json.is_file():
        return {"error": f"rc={p.returncode} stderr={p.stderr[-400:]} stdout={p.stdout[-400:]}"}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    z_vals = [r["game_cm"][2] / 100.0 for r in rows] if rows else [0.0]
    start_cm = data.get("initial", {}).get("position", [0.0, 0.0, 0.0])
    end_cm = rows[-1]["game_cm"] if rows else start_cm
    disp_3d = float(np.linalg.norm((np.array(end_cm) - np.array(start_cm)) / 100.0))
    return {
        "decisions_survived": len(rows),
        "end": data.get("end"),
        "start_goal_distance_m": data.get("start_goal_distance_m"),
        "best_goal_distance_m": data.get("best_goal_distance_m"),
        "max_progress_m": data.get("max_progress_m"),
        "end_3d_disp_m": round(disp_3d, 3),
        "min_z_m": round(min(z_vals), 3),
        "max_z_m": round(max(z_vals), 3),
        "mean_sim_vs_game_err_m": data.get("mean_sim_vs_game_err_m"),
        "max_sim_vs_game_err_m": data.get("max_sim_vs_game_err_m"),
        "wall_seconds": round(float(data.get("wall_seconds", 0.0)), 2),
        "pwm_analog": bool(pwm_analog),
        "camera_yaw_deg": float(camera_yaw_deg),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=128)  # 128 * 128 * 32 * 2 = 1,048,576 controls
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-decisions", type=int, default=200)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "dolphin_dr_pwm_transfer_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    level = ROOT / "levels" / "sweet_sweet_original.json"
    runs_dir = ROOT / "runs" / "dolphin_dr_transfer"
    runs_dir.mkdir(parents=True, exist_ok=True)

    nom_ckpt = runs_dir / "nominal_ppo.pt"
    dr_ckpt = runs_dir / "dr_ppo.pt"

    print("=== OPTION 4: DOLPHIN LIVE TRANSFER (DR + SIGMA-DELTA PWM) ===")
    nom_meta = train_sweet_policy(level, domain_rand=False, seed=args.seed, updates=args.updates, device=device, ckpt_path=nom_ckpt)
    print(f"  Trained nominal_ppo ({nom_meta['train_wall_s']}s): {nom_meta['sim_eval']}")
    dr_meta = train_sweet_policy(level, domain_rand=True, seed=args.seed, updates=args.updates, device=device, ckpt_path=dr_ckpt)
    print(f"  Trained dr_ppo      ({dr_meta['train_wall_s']}s): {dr_meta['sim_eval']}")

    trials = [
        ("nominal_digital_yaw0", nom_ckpt, False, 0.0),
        ("nominal_pwm_yaw_neg4.63", nom_ckpt, True, -4.63),
        ("dr_digital_yaw0", dr_ckpt, False, 0.0),
        ("dr_pwm_yaw_neg4.63", dr_ckpt, True, -4.63),
    ]
    live_results = {}
    for name, ckpt, pwm, yaw in trials:
        print(f"  Running live Dolphin trial: {name} (pwm={pwm}, yaw={yaw})...")
        r = run_live_dolphin_trial(
            ckpt, level, runs_dir / f"{name}.json", pwm_analog=pwm, camera_yaw_deg=yaw, max_decisions=args.max_decisions
        )
        live_results[name] = r
        print(f"    -> {r}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "level": "levels/sweet_sweet_original.json",
        "savestate": "RMGE01.s01 (BeltConveyerExGalaxy)",
        "max_decisions": args.max_decisions,
        "training": {
            "nominal_ppo": nom_meta,
            "dr_ppo": dr_meta,
        },
        "live_dolphin_trials": live_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
