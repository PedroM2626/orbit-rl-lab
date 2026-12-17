"""Live Closed-Loop Dolphin Transfer on Genuine SMG2 (SB4E01.s01 & SB4E01.s03) + Calibrated SMG1.

1. Re-evaluates SMG1 `dr_ppo.pt` on genuine `BeltConveyerExGalaxy` (`RMGE01.s01`) with
   `--pwm-analog --camera-yaw-deg -4.63 --calibrated-galaxy-air`.
2. Trains a matched 1,048,576-control Domain-Randomized `mask_obs=True` PPO policy on genuine
   SMG2 `levels/twisty_trials_original.json` (`spinning_spinning`) and runs live closed-loop
   trials in patched `Dolphin.exe` on genuine `Super Mario Galaxy 2 (USA)` across:
     - `SB4E01.s01` (`SecretAthleticGalaxy` — `spinning_spinning`) under `digital_8way` and `--pwm-analog`
     - `SB4E01.s03` (`SecretAthleticGalaxy` — `double_time`, zero-shot transfer!) under `--pwm-analog`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from benchmark_dolphin_dr_pwm_transfer import train_sweet_policy


def run_dolphin(
    course: str,
    ckpt: Path,
    level: Path,
    out_json: Path,
    *,
    pwm_analog: bool,
    camera_yaw_deg: float,
    calibrated_galaxy_air: bool = True,
    max_decisions: int = 180,
) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "dolphin_closed_loop.py"),
        "--course", course,
        "--checkpoint", str(ckpt),
        "--level", str(level),
        "--output", str(out_json),
        "--max-decisions", str(max_decisions),
        "--camera-yaw-deg", str(camera_yaw_deg),
    ]
    if pwm_analog:
        cmd.append("--pwm-analog")
    if calibrated_galaxy_air:
        cmd.append("--calibrated-galaxy-air")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
    if p.returncode != 0 or not out_json.is_file():
        return {"error": f"rc={p.returncode} stderr={p.stderr[-400:]} stdout={p.stdout[-400:]}"}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    start_cm = data.get("initial", {}).get("position", [0.0, 0.0, 0.0])
    end_cm = rows[-1]["game_cm"] if rows else start_cm
    disp_3d = float(np.linalg.norm((np.array(end_cm) - np.array(start_cm)) / 100.0))
    first30 = [r["sim_vs_game_err_m"] for r in rows[:30]]
    return {
        "course": course,
        "decisions_survived": len(rows),
        "end": data.get("end"),
        "start_goal_distance_m": data.get("start_goal_distance_m"),
        "best_goal_distance_m": data.get("best_goal_distance_m"),
        "max_progress_m": data.get("max_progress_m"),
        "end_3d_disp_m": round(disp_3d, 3),
        "first30_mean_sim_vs_game_err_m": round(float(np.mean(first30)), 3) if first30 else 0.0,
        "mean_sim_vs_game_err_m": data.get("mean_sim_vs_game_err_m"),
        "wall_seconds": round(float(data.get("wall_seconds", 0.0)), 2),
        "pwm_analog": bool(pwm_analog),
        "camera_yaw_deg": float(camera_yaw_deg),
        "calibrated_galaxy_air": bool(calibrated_galaxy_air),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-decisions", type=int, default=180)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "dolphin_smg2_live_transfer_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = ROOT / "runs" / "dolphin_dr_transfer"
    runs_dir.mkdir(parents=True, exist_ok=True)

    smg1_lvl = ROOT / "levels" / "sweet_sweet_original.json"
    smg2_lvl = ROOT / "levels" / "twisty_trials_original.json"
    smg1_ckpt = runs_dir / "dr_ppo.pt"
    smg2_ckpt = runs_dir / "twisty_dr_ppo.pt"

    print("=== LIVE SMG2 DOLPHIN TRANSFER + CALIBRATED SMG1 CHECK ===")
    if not smg1_ckpt.is_file():
        train_sweet_policy(smg1_lvl, domain_rand=True, seed=args.seed, updates=args.updates, device=device, ckpt_path=smg1_ckpt)

    tw_meta = train_sweet_policy(smg2_lvl, domain_rand=True, seed=args.seed, updates=args.updates, device=device, ckpt_path=smg2_ckpt)
    print(f"  Trained SMG2 twisty_dr_ppo ({tw_meta['train_wall_s']}s): {tw_meta['sim_eval']}")

    trials = [
        ("smg1_sweet_dr_pwm_calibrated", "sweet-sweet", smg1_ckpt, smg1_lvl, True, -4.63, True),
        ("smg2_twisty_s01_digital", "twisty", smg2_ckpt, smg2_lvl, False, 0.0, True),
        ("smg2_twisty_s01_pwm", "twisty", smg2_ckpt, smg2_lvl, True, 0.0, True),
        ("smg2_double_time_s03_pwm_zeroshot", "double-time", smg2_ckpt, smg2_lvl, True, 0.0, True),
    ]
    results = {}
    for name, course, ckpt, lvl, pwm, yaw, cal in trials:
        print(f"  Running live Dolphin trial: {name} (course={course}, pwm={pwm}, yaw={yaw})...")
        r = run_dolphin(
            course, ckpt, lvl, runs_dir / f"{name}.json",
            pwm_analog=pwm, camera_yaw_deg=yaw, calibrated_galaxy_air=cal, max_decisions=args.max_decisions,
        )
        results[name] = r
        print(f"    -> {r}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "smg2_training": tw_meta,
        "live_trials": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
