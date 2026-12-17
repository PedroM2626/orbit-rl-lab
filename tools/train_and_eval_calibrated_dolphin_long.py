"""Extended Calibrated mask_obs + Domain Randomization Training & Long-Horizon Live Dolphin Transfer.

Trains two 6,291,456-control GPU PPO policies (`mask_obs=True`, 27 actions, `sun.Policy`)
directly under the Dolphin-calibrated Galaxy physics (`jump_spin_drive`, `long_jump_drive`,
`air_fall_max_speed`, `airborne_from_jump`) + ramped Domain Randomization:
  1. `sweet_cal_dr_6m.pt`  on genuine SMG1 `levels/sweet_sweet_original.json`
  2. `twisty_cal_dr_6m.pt` on genuine SMG2 `levels/twisty_trials_original.json`

Then evaluates them live in patched `Dolphin.exe` for up to 1,000 decisions with
`--pwm-analog --calibrated-galaxy-air --dynamic-camera-yaw` across:
  - SMG1 `sweet-sweet` (`RMGE01.s01`)
  - SMG2 `twisty` (`SB4E01.s01`)
  - SMG2 `double-time` (`SB4E01.s03`, zero-shot)
  - SMG1 `center` (`RMGE01.s03`, zero-shot dynamic camera yaw test)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

from benchmark_dolphin_dr_pwm_transfer import train_sweet_policy


def make_calibrated_level(src: Path, dst: Path) -> Path:
    lvl_obj = json.loads(src.read_text(encoding="utf-8"))
    pp = lvl_obj.setdefault("player_physics", {})
    pp["air_fall_max_speed"] = 4.2
    asr = pp.get("air_spin_response")
    if isinstance(asr, dict):
        asr["long_jump_drive"] = {
            "initial_speed": 1.575,
            "acceleration_per_control": 0.215,
            "max_speed": 4.5,
            "tail_acceleration_per_control": 0.18,
            "coast_multiplier": 0.96,
            "measured_directions": True,
        }
        asr["jump_spin_drive"] = {
            "initial_speed": 2.75,
            "acceleration_per_control": 0.22,
            "max_speed": 4.5,
            "tail_acceleration_per_control": 0.15,
            "coast_multiplier": 0.96,
            "measured_directions": False,
        }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(lvl_obj), encoding="utf-8")
    return dst


def run_dolphin_long(
    course: str,
    ckpt: Path,
    level: Path,
    out_json: Path,
    *,
    max_decisions: int = 1000,
    dynamic_camera_yaw: bool = True,
) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "dolphin_closed_loop.py"),
        "--course", course,
        "--checkpoint", str(ckpt),
        "--level", str(level),
        "--output", str(out_json),
        "--max-decisions", str(max_decisions),
        "--pwm-analog",
        "--calibrated-galaxy-air",
    ]
    if dynamic_camera_yaw:
        cmd.append("--dynamic-camera-yaw")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or not out_json.is_file():
        return {"error": f"rc={p.returncode} stderr={p.stderr[-400:]} stdout={p.stdout[-400:]}"}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    rows = data.get("rows", [])
    start_cm = data.get("initial", {}).get("position", [0.0, 0.0, 0.0])
    end_cm = rows[-1]["game_cm"] if rows else start_cm
    disp_3d = float(np.linalg.norm((np.array(end_cm) - np.array(start_cm)) / 100.0))
    return {
        "course": course,
        "decisions_survived": len(rows),
        "end": data.get("end"),
        "completed_star": bool(data.get("end", {}).get("reason") == "complete"),
        "start_goal_distance_m": data.get("start_goal_distance_m"),
        "best_goal_distance_m": data.get("best_goal_distance_m"),
        "max_progress_m": data.get("max_progress_m"),
        "end_3d_disp_m": round(disp_3d, 3),
        "mean_sim_vs_game_err_m": data.get("mean_sim_vs_game_err_m"),
        "initial_camera_yaw_deg": data.get("camera_yaw_deg"),
        "final_camera_yaw_deg": data.get("final_camera_yaw_deg"),
        "yaw_tracker_updates": data.get("yaw_tracker_updates", 0),
        "wall_seconds": round(float(data.get("wall_seconds", 0.0)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=768)  # 768 * 128 * 32 * 2 = 6,291,456 controls
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-decisions", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "dolphin_calibrated_6m_live_transfer_20261217.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = ROOT / "runs" / "dolphin_cal_6m"
    runs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.gettempdir()) / "orbit_cal_6m"

    smg1_cal = make_calibrated_level(ROOT / "levels" / "sweet_sweet_original.json", tmp_dir / "sweet_cal.json")
    smg2_cal = make_calibrated_level(ROOT / "levels" / "twisty_trials_original.json", tmp_dir / "twisty_cal.json")
    center_lvl = ROOT / "levels" / "center_of_the_universe_original.json"

    smg1_ckpt = runs_dir / "sweet_cal_dr_6m.pt"
    smg2_ckpt = runs_dir / "twisty_cal_dr_6m.pt"

    print(f"=== EXTENDED CALIBRATED DR TRAINING ({args.updates * 128 * 32 * 2:,} controls/stage) + LIVE DOLPHIN ===")
    smg1_meta = train_sweet_policy(smg1_cal, domain_rand=True, seed=args.seed, updates=args.updates, device=device, ckpt_path=smg1_ckpt)
    print(f"  Trained sweet_cal_dr_6m  ({smg1_meta['train_wall_s']}s): {smg1_meta['sim_eval']}")
    smg2_meta = train_sweet_policy(smg2_cal, domain_rand=True, seed=args.seed, updates=args.updates, device=device, ckpt_path=smg2_ckpt)
    print(f"  Trained twisty_cal_dr_6m ({smg2_meta['train_wall_s']}s): {smg2_meta['sim_eval']}")

    trials = [
        ("smg1_sweet_6m_live_dyn_yaw", "sweet-sweet", smg1_ckpt, ROOT / "levels" / "sweet_sweet_original.json"),
        ("smg2_twisty_6m_live_dyn_yaw", "twisty", smg2_ckpt, ROOT / "levels" / "twisty_trials_original.json"),
        ("smg2_double_time_6m_live_zeroshot", "double-time", smg2_ckpt, ROOT / "levels" / "twisty_trials_original.json"),
        ("smg1_center_live_dyn_yaw_probe", "center", smg1_ckpt, center_lvl),
    ]
    live = {}
    for name, course, ckpt, lvl in trials:
        print(f"  Running live Dolphin ({args.max_decisions} max dec): {name}...")
        r = run_dolphin_long(course, ckpt, lvl, runs_dir / f"{name}.json", max_decisions=args.max_decisions, dynamic_camera_yaw=True)
        live[name] = r
        print(f"    -> {r}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "controls_per_stage": int(args.updates * 128 * 32 * 2),
        "max_decisions": args.max_decisions,
        "training": {
            "sweet_cal_dr_6m": smg1_meta,
            "twisty_cal_dr_6m": smg2_meta,
        },
        "live_dolphin_trials": live,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
