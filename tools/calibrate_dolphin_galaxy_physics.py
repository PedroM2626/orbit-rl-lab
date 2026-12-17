"""Paired Simulator vs. Live Patched Dolphin Physics Calibration (SMG1 RMGE01.s01 & SMG2 SB4E01.s01).

Runs four canonical maneuvers identically in live patched Dolphin and Orbit's native Rust
simulator (`BatchEnv`) on genuine retail Galaxy 1 (`BeltConveyerExGalaxy`, `RMGE01.s01`)
and Galaxy 2 (`SecretAthleticGalaxy`, `SB4E01.s01`):
  1. `M1_forward_walk`:   30 decisions holding forward (isolates walk speed & conveyor drag)
  2. `M2_running_jump`:   10 fwd + 6 fwd+jump + 14 fwd (isolates running jump apex & gravity)
  3. `M3_jump_air_spin`:  8 fwd + 5 fwd+jump + 2 fwd+spin + 15 fwd (isolates air-spin lift & drag)
  4. `M4_long_jump_spin`: 10 fwd + 2 crouch+jump + 4 fwd + 2 spin + 12 fwd (isolates LJ+Spin horizontal speed)

Records per-decision 3D position/velocity error (`sim_vs_game_err_m`, `err_xz_m`, `err_y_m`),
horizontal speed ratio, and peak jump height delta before and after `src/sim.rs` calibration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]

from compare_dolphin import COURSES, ROMS, controls
from dolphin_closed_loop import CENTER_OFFSET_Y, SigmaDeltaAnalogBridge, rotate_stick
from mario_rl.env import BatchEnv


def build_maneuvers(n_dec: int = 30) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Return {name: [(first_row, hold_row), ...]} for repeat=2 (30 Hz) decisions."""
    fwd = np.array([0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    fwd_jmp = np.array([0.0, -1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    fwd_spn = np.array([0.0, -1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    fwd_lj = np.array([0.0, -1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    m1 = [(fwd, fwd) for _ in range(n_dec)]

    m2 = []
    for i in range(n_dec):
        if 10 <= i < 16:
            m2.append((fwd_jmp if i == 10 else fwd_jmp, fwd_jmp))
        else:
            m2.append((fwd, fwd))

    m3 = []
    for i in range(n_dec):
        if 8 <= i < 13:
            m3.append((fwd_jmp, fwd_jmp))
        elif 13 <= i < 15:
            m3.append((fwd_spn, fwd))
        else:
            m3.append((fwd, fwd))

    m4 = []
    for i in range(n_dec):
        if i == 10:
            m4.append((fwd_lj, fwd_jmp))
        elif i == 11:
            m4.append((fwd_jmp, fwd))
        elif i == 15:
            m4.append((fwd_spn, fwd))
        else:
            m4.append((fwd, fwd))

    return {
        "M1_forward_walk": m1,
        "M2_running_jump": m2,
        "M3_jump_air_spin": m3,
        "M4_long_jump_spin": m4,
    }


def run_course_maneuvers(
    course_key: str,
    harness: Path,
    states: Path,
    dolphin_path: Path,
    *,
    camera_yaw_deg: float = 0.0,
    warmup_decisions: int = 0,
    pwm_analog: bool = True,
    calibrated: bool = False,
    n_dec: int = 30,
) -> dict:
    sys.path[:0] = [str(harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config_file, slot, expected_stage, level_file, variant = COURSES[course_key]
    level = ROOT / "levels" / level_file
    if calibrated:
        import tempfile
        lvl_obj = json.loads(level.read_text(encoding="utf-8"))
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
        tmp_lvl = Path(tempfile.gettempdir()) / f"orbit_cal_maneuver_{course_key}.json"
        tmp_lvl.write_text(json.dumps(lvl_obj), encoding="utf-8")
        level = tmp_lvl
    cfg = load_config(harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    state_path = states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    rom_path = states / ROMS[game_id]

    cfg["paths"].update(
        dolphin=str(dolphin_path.resolve()),
        rom=str(rom_path.resolve()),
        assets=str(states.resolve()),
        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "cal_template"),
        runs=str(ROOT / "runs" / "dolphin_calibration"),
    )
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend="D3D", startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot

    maneuvers = build_maneuvers(n_dec=n_dec)
    yaw_rad = math.radians(camera_yaw_deg)
    results = {}

    for m_name, seq in maneuvers.items():
        dolphin = None
        try:
            dolphin = NativeDolphin(cfg)
            # Advance past savestate intro input-lockout frames (measured per savestate)
            for _ in range(max(0, warmup_decisions) * 2):
                dolphin.advance([])
            init = dolphin.memory.sample()
            if init.stage != expected_stage:
                raise RuntimeError(f"Expected {expected_stage}, got {init.stage}")
            pwm = SigmaDeltaAnalogBridge() if pwm_analog else None
            rows = []
            with BatchEnv(level, variant=variant, num_envs=1, seed=0) as sim:
                sim.reset(seed=0)
                if calibrated:
                    # 1 idle settle step resolves static spawn floor-clearance offset (e.g. +0.40 m on Twisty, -0.15 m on Sweet Sweet)
                    idle = np.zeros((1, 5), dtype=np.float32)
                    for _ in range(4):
                        sim.step(idle)
                g0 = np.array(init.position, dtype=np.float64) / 100.0 + np.array([0.0, CENTER_OFFSET_Y, 0.0])
                s0 = sim.observations[0, 0:3].astype(np.float64) * 50.0
                init_offset = g0 - s0
                prev_g = g0.copy()
                prev_s = s0.copy()
                prev_sf = int(init.scene_frame)

                for i, (first_r, hold_r) in enumerate(seq):
                    for k in range(2):
                        raw_r = first_r if k == 0 else hold_r
                        d_row = rotate_stick(raw_r, yaw_rad)
                        if pwm is not None:
                            d_row = pwm.quantize_row(d_row)
                        dolphin.advance(controls(d_row))
                        # Simulator runs in world frame; camera_yaw_deg cancels the game's camera offset
                        sim.step(raw_r[None])
                        sample = dolphin.memory.sample()

                    sf = int(sample.scene_frame)
                    dt_g = max(1, sf - prev_sf) / 60.0
                    prev_sf = sf
                    g_pos = np.array(sample.position, dtype=np.float64) / 100.0 + np.array([0.0, CENTER_OFFSET_Y, 0.0])
                    s_pos = sim.observations[0, 0:3].astype(np.float64) * 50.0
                    # Measure relative displacement from start so constant spawn offset doesn't mask physics drift
                    g_rel = g_pos - g0
                    s_rel = s_pos - s0
                    err_vec = s_rel - g_rel
                    err_3d = float(np.linalg.norm(err_vec))
                    err_xz = float(np.linalg.norm([err_vec[0], err_vec[2]]))
                    err_y = float(abs(err_vec[1]))
                    g_vel = (g_pos - prev_g) / dt_g
                    s_vel = sim.observations[0, 3:6].astype(np.float64) * 20.0
                    prev_g, prev_s = g_pos, s_pos

                    rows.append(
                        {
                            "i": i,
                            "g_rel": [round(float(v), 3) for v in g_rel],
                            "s_rel": [round(float(v), 3) for v in s_rel],
                            "err_3d_m": round(err_3d, 3),
                            "err_xz_m": round(err_xz, 3),
                            "err_y_m": round(err_y, 3),
                            "g_hspeed": round(float(np.linalg.norm([g_vel[0], g_vel[2]])), 3),
                            "s_hspeed": round(float(np.linalg.norm([s_vel[0], s_vel[2]])), 3),
                            "g_vy": round(float(g_vel[1]), 3),
                            "s_vy": round(float(s_vel[1]), 3),
                            "g_grounded": bool(sample.grounded),
                            "s_grounded": bool(sim.observations[0, 12] > 0.5),
                            "g_dead": bool(sample.dead),
                        }
                    )
                    if sample.dead:
                        break

                errs = [r["err_3d_m"] for r in rows]
                errs_xz = [r["err_xz_m"] for r in rows]
                errs_y = [r["err_y_m"] for r in rows]
                g_max_y = max(r["g_rel"][1] for r in rows)
                s_max_y = max(r["s_rel"][1] for r in rows)
                results[m_name] = {
                    "decisions": len(rows),
                    "init_offset_m": [round(float(v), 3) for v in init_offset],
                    "mean_err_3d_m": round(float(np.mean(errs)), 3),
                    "max_err_3d_m": round(float(np.max(errs)), 3),
                    "end_err_3d_m": round(float(errs[-1]), 3),
                    "mean_err_xz_m": round(float(np.mean(errs_xz)), 3),
                    "mean_err_y_m": round(float(np.mean(errs_y)), 3),
                    "g_peak_y_m": round(float(g_max_y), 3),
                    "s_peak_y_m": round(float(s_max_y), 3),
                    "g_end_rel": rows[-1]["g_rel"],
                    "s_end_rel": rows[-1]["s_rel"],
                    "sample_rows": [rows[0], rows[min(9, len(rows)-1)], rows[min(14, len(rows)-1)], rows[min(19, len(rows)-1)], rows[-1]],
                }
                print(
                    f"  [{course_key} | {m_name:18s}] mean_err={results[m_name]['mean_err_3d_m']:.3f}m "
                    f"(xz={results[m_name]['mean_err_xz_m']:.3f}m, y={results[m_name]['mean_err_y_m']:.3f}m) "
                    f"peak_y: game={g_max_y:.2f}m sim={s_max_y:.2f}m "
                    f"end_g={rows[-1]['g_rel']} end_s={rows[-1]['s_rel']}"
                )
        finally:
            if dolphin is not None:
                dolphin.close()

    return {
        "course": course_key,
        "stage": expected_stage,
        "savestate": f"{game_id}.s{slot:02d}",
        "camera_yaw_deg": camera_yaw_deg,
        "pwm_analog": pwm_analog,
        "mean_across_maneuvers_err_3d_m": round(float(np.mean([v["mean_err_3d_m"] for v in results.values()])), 3),
        "maneuvers": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="before")
    ap.add_argument("--calibrated", action="store_true")
    ap.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    ap.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    ap.add_argument("--dolphin", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/.local/native-dolphin/Dolphin.exe"))
    ap.add_argument("--n-dec", type=int, default=30)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    out = args.out or (ROOT / "benchmarks" / f"galaxy_dolphin_paired_calibration_{args.tag}_20261217.json")
    print(f"=== PAIRED DOLPHIN vs SIMULATOR PHYSICS CALIBRATION ({args.tag}, calibrated={args.calibrated}) ===")
    smg1 = run_course_maneuvers("sweet-sweet", args.harness, args.states, args.dolphin, camera_yaw_deg=-4.63, warmup_decisions=0, pwm_analog=True, calibrated=args.calibrated, n_dec=args.n_dec)
    center = run_course_maneuvers("center", args.harness, args.states, args.dolphin, camera_yaw_deg=223.8, warmup_decisions=2 if args.calibrated else 0, pwm_analog=True, calibrated=args.calibrated, n_dec=args.n_dec)
    smg2 = run_course_maneuvers("twisty", args.harness, args.states, args.dolphin, camera_yaw_deg=0.0, warmup_decisions=5 if args.calibrated else 0, pwm_analog=True, calibrated=args.calibrated, n_dec=args.n_dec)
    smg2_dt = run_course_maneuvers("double-time", args.harness, args.states, args.dolphin, camera_yaw_deg=0.0, warmup_decisions=5 if args.calibrated else 0, pwm_analog=True, calibrated=args.calibrated, n_dec=args.n_dec)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "calibrated": bool(args.calibrated),
        "n_decisions": args.n_dec,
        "smg1_sweet_sweet": smg1,
        "smg1_center": center,
        "smg2_twisty_trials": smg2,
        "smg2_double_time": smg2_dt,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
