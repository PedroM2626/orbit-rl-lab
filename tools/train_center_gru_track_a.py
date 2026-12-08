"""Train and evaluate a closed-loop continuous GRU neural policy on Center of the Universe original (Track A).

Strictly labeled as Track A (distilled from the verified 7,231-control canonical course replay
`examples/sequences/center_course_before_bowser.json` — NOT zero-route Track B). Evaluates the
frozen neural policy in closed-loop `full_start` rollouts (16 episodes, seeds 1000..1015).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv
from mario_rl.benchmark_suite import BenchmarkConfig, native_vector_observation


class ContinuousGRUActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1)
        self.stick_head = nn.Linear(hidden, 2)
        self.btn_head = nn.Linear(hidden, 3)

    def forward(self, obs_seq: torch.Tensor, h: torch.Tensor | None = None):
        # obs_seq: (T, B, obs_dim)
        feats = self.encoder(obs_seq)
        out, h_next = self.gru(feats, h)
        stick = torch.tanh(self.stick_head(out))
        btn_logits = self.btn_head(out)
        return stick, btn_logits, h_next

    @torch.no_grad()
    def act_step(self, obs: np.ndarray, h: torch.Tensor | None, device: str) -> tuple[np.ndarray, torch.Tensor]:
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1, B, D)
        stick, btn_logits, h_next = self.forward(x, h)
        s = stick.squeeze(0).cpu().numpy()
        b = (btn_logits.squeeze(0) > 0.0).float().cpu().numpy()
        act = np.concatenate([s, b], axis=-1).astype(np.float32)
        return act, h_next


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/center_of_the_universe_original.json")
    parser.add_argument("--variant", default="course_before_bowser")
    parser.add_argument("--sequence", type=Path, default=ROOT / "examples/sequences/center_course_before_bowser.json")
    parser.add_argument("--obs", default="lidar", choices=("vector", "lidar"))
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/center_original_track_a_gru")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/center_original_track_a_gru_20261208.json")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seq = json.loads(args.sequence.read_text(encoding="utf-8-sig"))
    ctrls = np.asarray(seq["controls"], dtype=np.float32)[:, :5]
    sr = BenchmarkConfig().sensor_range

    obs_list = []
    act_list = []
    with BatchEnv(str(args.level), variant=args.variant, num_envs=1, seed=0) as env:
        env.reset(seed=0)
        for t in range(len(ctrls)):
            obs_list.append(native_vector_observation(env, args.obs, sensor_range=sr)[0].copy())
            act_list.append(ctrls[t].copy())
            _, _, term, trunc, _ = env.step(ctrls[t : t + 1])
            if bool(term[0] or trunc[0]):
                break

    obs_arr = np.asarray(obs_list, dtype=np.float32)
    act_arr = np.asarray(act_list, dtype=np.float32)
    obs_mean = obs_arr.mean(axis=0)
    obs_std = np.maximum(obs_arr.std(axis=0), 1e-3)
    obs_norm = (obs_arr - obs_mean) / obs_std

    device = args.device if torch.cuda.is_available() else "cpu"
    model = ContinuousGRUActor(obs_arr.shape[1], hidden=args.hidden).to(device)
    obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(1)  # (T, 1, D)
    stick_t = torch.as_tensor(act_arr[:, :2], dtype=torch.float32, device=device).unsqueeze(1)
    btn_t = torch.as_tensor((act_arr[:, 2:5] > 0.5).astype(np.float32), dtype=torch.float32, device=device).unsqueeze(1)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3, eps=1e-5, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    t0 = time.perf_counter()
    final_loss = 0.0
    btn_err = 999999
    stick_mae = 999.0
    for ep in range(args.epochs):
        stick_p, btn_l, _ = model(obs_t)
        loss_s = F.mse_loss(stick_p, stick_t)
        loss_b = F.binary_cross_entropy_with_logits(btn_l, btn_t)
        loss = loss_s * 5.0 + loss_b
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (ep + 1) % 50 == 0 or ep == args.epochs - 1:
            with torch.no_grad():
                btn_err = int(((btn_l > 0.0).float() != btn_t).sum().item())
                stick_mae = float((stick_p - stick_t).abs().mean().item())
                final_loss = float(loss.item())
            print(
                f"[Track A GRU ep {ep+1:4d}/{args.epochs}] loss={final_loss:.5f} | stick_mae={stick_mae:.5f} | btn_err={btn_err}/{len(act_arr)*3} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            if btn_err == 0 and stick_mae < 0.005:
                break
    train_s = time.perf_counter() - t0

    ckpt_path = args.out_dir / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "obs_dim": int(obs_arr.shape[1]),
            "hidden": int(args.hidden),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "obs_mode": args.obs,
            "variant": args.variant,
        },
        ckpt_path,
    )

    # Closed-loop full_start evaluation (16 episodes, seeds 1000..1015)
    model.eval()
    lvl_doc = json.loads(args.level.read_text(encoding="utf-8-sig"))
    goal_pos = np.array([604.079959564209, 354.2779550170899, 1299.518277080059], dtype=np.float64)
    for item in lvl_doc.get("stars", []) + lvl_doc.get("collectibles", []):
        if item.get("id") == "course_finish_before_bowser":
            goal_pos = np.asarray(item["position"], dtype=np.float64)

    successes = 0
    clean_successes = 0
    ep_steps = []
    ep_best_dist = []
    ep_hp = []
    ep_deaths = []
    max_step_dp = 0.0
    for ep_i in range(args.eval_episodes):
        sd = 1000 + ep_i
        with BatchEnv(str(args.level), variant=args.variant, num_envs=1, seed=sd) as env:
            env.reset(seed=sd)
            h = None
            prev = env.observations[0, :3].astype(np.float64) * 50.0
            best_d = float(np.linalg.norm(prev - goal_pos))
            succ = False
            st = {}
            for t in range(len(act_arr) + 200):
                o = native_vector_observation(env, args.obs, sensor_range=sr)
                o_n = ((o - obs_mean) / obs_std).astype(np.float32)
                act, h = model.act_step(o_n, h, device)
                _, _, term, trunc, _ = env.step(act)
                p = env.observations[0, :3].astype(np.float64) * 50.0
                best_d = min(best_d, float(np.linalg.norm(p - goal_pos)))
                max_step_dp = max(max_step_dp, float(np.linalg.norm(p - prev)))
                prev = p
                if bool(term[0] or trunc[0]):
                    st = env.state(0)
                    succ = bool(st.get("success", False))
                    break
            ep_steps.append(t + 1)
            ep_best_dist.append(round(best_d, 2))
            hp = float(st.get("health", 8.0))
            dth = int(st.get("deaths", 0))
            ep_hp.append(hp)
            ep_deaths.append(dth)
            if succ:
                successes += 1
                if dth == 0 and hp >= 8.0:
                    clean_successes += 1

    report = {
        "study": "center_original_track_a_gru",
        "track": "known_route_distillation",
        "level": args.level.name,
        "variant": args.variant,
        "obs_mode": args.obs,
        "demo_steps": int(len(act_arr)),
        "train_seconds": round(train_s, 2),
        "final_loss": round(final_loss, 6),
        "final_stick_mae": round(stick_mae, 6),
        "final_btn_errors": int(btn_err),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "eval_full_start_greedy": {
            "episodes": args.eval_episodes,
            "successes": successes,
            "success_rate": successes / max(1, args.eval_episodes),
            "clean_successes": clean_successes,
            "mean_steps": float(np.mean(ep_steps)),
            "min_best_goal_dist_m": float(np.min(ep_best_dist)),
            "mean_best_goal_dist_m": float(np.mean(ep_best_dist)),
            "mean_hp": float(np.mean(ep_hp)),
            "mean_deaths": float(np.mean(ep_deaths)),
            "max_step_dp_m": round(max_step_dp, 2),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
