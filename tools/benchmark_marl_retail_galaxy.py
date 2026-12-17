"""Option 4: True-3D MARL on Genuine Retail Super Mario Galaxy 1/2 Stages.

Runs batched GPU MARL (`MarlBatchEnv`) with heterogeneous Galaxy `Mario` vs `Luigi`
physics (`characters=("mario", "luigi", "mario", "luigi")`), native 3D agent-to-agent
elastic body collision (`body_collision=True`), and factorized `MultiDiscrete([9,2,2,2])`
heads on:
  1. `levels/sweet_sweet_original.json` (`scenario_1`, 14,716 retail SMG1 triangles):
     - `coin_hoard` across `IPPO`, `MAPPO`, `CommMAPPO` + slot-swapped Bradley-Terry Elo
       tournament (`32` matches/pair)
     - True-3D native Rust z-buffer GIF (`docs/media/marl_sweet_sweet_retail_mario_luigi.gif`)
  2. `levels/twisty_trials_original.json` (`spinning_spinning`, 2,290 retail SMG2 triangles):
     - `race` with `Mario/Luigi` heterogeneous collision (`IPPO`, `CommMAPPO`)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.marl import MarlConfig, evaluate_marl_tournament
from render_marl_video import render_marl_gif
from train_marl import train_marl_run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "marl_retail_galaxy_20261217.json")
    args = p.parse_args(argv)

    sweet = ROOT / "levels" / "sweet_sweet_original.json"
    twisty = ROOT / "levels" / "twisty_trials_original.json"
    for f in (sweet, twisty):
        if not f.is_file():
            raise FileNotFoundError(f"Genuine retail level missing: {f}")

    chars = ("mario", "luigi", "mario", "luigi")
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "retail_local_only": True,
        "characters": list(chars),
        "body_collision": True,
        "action_head": "factorized",
        "sweet_sweet_retail_coin_hoard": {},
        "twisty_trials_retail_race": {},
        "rendered_3d_gif": {},
    }

    # 1. Genuine Sweet Sweet Retail: 4-agent Mario vs Luigi coin_hoard + Bradley-Terry Elo tournament
    print("=== 1. Genuine sweet_sweet_original.json MARL coin_hoard (Mario vs Luigi, body_collision) ===", flush=True)
    sweet_runs = {}
    sweet_policies: dict[str, object] = {"Random": None}
    for algo in ("ippo", "mappo", "comm_mappo"):
        cfg = MarlConfig(
            level=sweet,
            variant="scenario_1",
            mode="coin_hoard",
            num_arenas=64,
            num_agents=4,
            max_steps=260,
            step_repeat=2,
            action_head="factorized",
            body_collision=True,
            characters=chars,
            use_gpu=torch.cuda.is_available(),
            seed=42,
        )
        res = train_marl_run(cfg, algo, steps=32, updates=45, hidden=192)
        sweet_policies[algo.upper()] = res.pop("policies")["shared"]
        sweet_runs[algo] = res
        print(
            f"  [sweet_retail] {algo:10s} -> {res['controls_per_sec']:7.0f} ctrl/s | "
            f"eps={res['episodes_completed']} | rew={res['final_mean_step_reward']:.4f}",
            flush=True,
        )

    tourney_cfg = MarlConfig(
        level=sweet,
        variant="scenario_1",
        mode="coin_hoard",
        num_arenas=32,
        num_agents=4,
        max_steps=260,
        step_repeat=2,
        action_head="factorized",
        body_collision=True,
        characters=chars,
        use_gpu=torch.cuda.is_available(),
        seed=1042,
    )
    tourney = evaluate_marl_tournament(tourney_cfg, sweet_policies, matches_per_pair=32, seed=1042)
    print("  [sweet_retail] Bradley-Terry Elo:", tourney["bradley_terry_elo"], flush=True)
    report["sweet_sweet_retail_coin_hoard"] = {"runs": sweet_runs, "tournament": tourney}

    # 2. Genuine Twisty Trials Retail: 4-agent Mario vs Luigi race with body_collision
    print("=== 2. Genuine twisty_trials_original.json MARL race (Mario vs Luigi, body_collision) ===", flush=True)
    twisty_runs = {}
    for algo in ("ippo", "comm_mappo"):
        cfg = MarlConfig(
            level=twisty,
            variant="spinning_spinning",
            mode="race",
            num_arenas=64,
            num_agents=4,
            max_steps=260,
            step_repeat=2,
            action_head="factorized",
            body_collision=True,
            characters=chars,
            use_gpu=torch.cuda.is_available(),
            seed=42,
        )
        res = train_marl_run(cfg, algo, steps=32, updates=45, hidden=192)
        res.pop("policies", None)
        twisty_runs[algo] = res
        print(
            f"  [twisty_retail] {algo:10s} -> {res['controls_per_sec']:7.0f} ctrl/s | "
            f"eps={res['episodes_completed']} | wins={res['team_or_race_wins']} | rew={res['final_mean_step_reward']:.4f}",
            flush=True,
        )
    report["twisty_trials_retail_race"] = twisty_runs

    # 3. Render true-3D native Rust z-buffer GIF on genuine sweet_sweet_original.json (Mario vs Luigi)
    print("=== 3. Rendering true-3D native Rust GIF on genuine sweet_sweet_original.json ===", flush=True)
    gif_info = render_marl_gif(
        sweet,
        "coin_hoard",
        "ippo",
        ROOT / "docs" / "media" / "marl_sweet_sweet_retail_mario_luigi.gif",
        num_agents=4,
        action_head="factorized",
        body_collision=True,
        characters=chars,
        train_updates=40,
        max_steps=180,
        stride=3,
        fps=12,
        seed=42,
        snapshot_path=ROOT / "docs" / "screenshots" / "marl_sweet_sweet_retail_mario_luigi.png",
    )
    print("  GIF:", gif_info, flush=True)
    report["rendered_3d_gif"] = gif_info

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Retail Galaxy MARL report to {args.out}")


if __name__ == "__main__":
    main()
