"""Failure-mode diagnostic for the Chaos Spatial-CNN policy (no training, no synthetic data).

Rolls out a saved checkpoint on real simulator episodes and records, per episode, *why* it ended:
timeout (`truncated`) vs. termination (`terminated`), simulated time at the end, coins collected,
whether a Cosmic Clone hit (HP drop) happened shortly before termination, and the final altitude
relative to the spawn altitude (a large excursion means a fall off the course).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from mario_rl import BatchEnv
from train_chaos_spatial_rl import (
    ACTION26,
    ACTION26_HOLD,
    COMBINED_RAYS,
    HybridSpatialEgocentricAgent,
    SpatialMapTracker,
    build_hybrid_obs,
)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--level", default="levels/luigis_purple_coin_chaos_smg2_clones.json")
    ap.add_argument("--variant", default="scenario_2")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--hit-window-steps", type=int, default=60)
    ap.add_argument("--fall-dy-m", type=float, default=8.0)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
    in_ch = int(ck.get("in_channels", 5))
    surf_ch = bool(ck.get("surface_channels", in_ch == 7))
    agent = HybridSpatialEgocentricAgent(
        ck["vec_dim"], ck["num_actions"], grid_size=ck["grid_size"], in_channels=in_ch
    ).to(device)
    agent.load_state_dict(ck["state_dict"])
    agent.eval()
    rep = int(ck["action_repeat"])

    n = args.episodes
    env = BatchEnv(args.level, variant=args.variant, num_envs=n, seed=args.seed)
    raw, _ = env.reset(seed=args.seed)
    tracker = SpatialMapTracker(
        args.level, args.variant, n, grid_size=ck["grid_size"], surface_channels=surf_ch
    )
    tracker.reset_all(raw)
    sense = np.empty((n, COMBINED_RAYS.shape[0]), dtype=np.float32)
    prev_act = np.zeros((n, 5), dtype=np.float32)

    y0 = raw[:, 1] * 50.0
    done = np.zeros(n, dtype=bool)
    step = np.zeros(n, dtype=np.int32)
    last_hit = np.full(n, -10**6, dtype=np.int64)
    prev_hp = raw[:, 13] * 8.0
    rec = [None] * n

    for _ in range(5600 // rep + 2):
        if done.all():
            break
        vec, grid, _, _ = build_hybrid_obs(env, tracker, raw, prev_act, sense)
        logits, _ = agent(torch.from_numpy(vec).to(device), torch.from_numpy(grid).to(device))
        idx = logits.argmax(-1).cpu().numpy() if args.greedy else Categorical(logits=logits).sample().cpu().numpy()
        first, hold = ACTION26[idx], ACTION26_HOLD[idx]
        for r in range(rep):
            raw, _, term, trunc, _ = env.step(first if r == 0 else hold)
            tracker.record_substep(raw, ~done)
            hp = raw[:, 13] * 8.0
            for i in range(n):
                if done[i]:
                    continue
                step[i] += 1
                if hp[i] < prev_hp[i] - 0.5:
                    last_hit[i] = step[i]
                prev_hp[i] = hp[i]
                if term[i] or trunc[i]:
                    done[i] = True
                    st = env.state(i)
                    rec[i] = {
                        "terminated": bool(term[i]),
                        "truncated": bool(trunc[i]),
                        "success": bool(st.get("success")),
                        "time_s": round(float(st["time"]), 1),
                        "coins": int(st["purple_coins"]),
                        "hp_end": int(st["health"]),
                        "hit_within_window": bool(step[i] - last_hit[i] <= args.hit_window_steps),
                        "dy_from_spawn_m": round(float(raw[i, 1] * 50.0 - y0[i]), 1),
                    }
            if done.all():
                break
        prev_act = first.copy()
    env.close()

    rows = [r for r in rec if r is not None]
    term_rows = [r for r in rows if r["terminated"] and not r["success"]]
    timeout_rows = [r for r in rows if r["truncated"]]
    fell = [r for r in term_rows if abs(r["dy_from_spawn_m"]) >= args.fall_dy_m]
    hit_then_end = [r for r in term_rows if r["hit_within_window"]]
    coins = np.array([r["coins"] for r in rows])
    summary = {
        "checkpoint": args.checkpoint,
        "mode": "greedy" if args.greedy else "sampled",
        "episodes": len(rows),
        "distinct_coin_totals": int(len(set(coins.tolist()))),
        "coins_mean": round(float(coins.mean()), 2),
        "coins_p50": float(np.percentile(coins, 50)),
        "coins_p90": float(np.percentile(coins, 90)),
        "coins_max": int(coins.max()),
        "ended_by_termination": len(term_rows),
        "ended_by_timeout": len(timeout_rows),
        "successes": sum(r["success"] for r in rows),
        "termination_with_large_altitude_excursion": len(fell),
        "termination_within_hit_window_of_a_clone_hit": len(hit_then_end),
        "mean_time_at_end_s": round(float(np.mean([r["time_s"] for r in rows])), 1),
        "mean_time_left_s_if_terminated": round(float(np.mean([120.0 - r["time_s"] for r in term_rows])), 1) if term_rows else None,
        "hit_window_steps": args.hit_window_steps,
        "fall_dy_m": args.fall_dy_m,
    }
    print(json.dumps(summary, indent=2))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
