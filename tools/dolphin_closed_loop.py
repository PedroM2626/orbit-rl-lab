"""Run a trained Sweet Sweet policy in the real game (patched Dolphin), closed loop.

The policy is the simulator-trained checkpoint, unchanged. Each decision its observation is built from the real
game: Mario's position, from which velocity and facing are derived, grounded and health come from game RAM, and the lidar
rays are cast against the imported level geometry from the real position. The remaining observation slots come from a
mirror simulator stepped with the same controls (level clock, time features); with a `--mask-obs` checkpoint every slot
that would depend on the simulator's own body position is zero. The controls go to Dolphin as keys (8-way stick, jump,
crouch). Nothing in the game state is ever written: Dolphin is only read and driven, and no recorded route is used.

  C:/Users/Acer/Downloads/smg-rl/.venv/Scripts/python.exe tools/dolphin_closed_loop.py \
      --checkpoint runs/sweet_pure_rl/explore_b/best.pt --output runs/sweet_pure_rl/dolphin/closed_b.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python"), str(ROOT / "examples")]
import train_sweet_pure_rl as T  # noqa: E402
from compare_dolphin import COURSES, ROMS, controls  # noqa: E402
from calibrate_emulator_start import BODY_RADIUS, align_start  # noqa: E402
from mario_rl.rollout import crouch_masked_in_air  # noqa: E402
from mario_rl.sensors import body_rays  # noqa: E402

CENTER_OFFSET_Y = BODY_RADIUS

# Measured live-Dolphin savestate camera yaw & intro input-lockout warmup decisions per course.
COURSE_CALIBRATION = {
    "sweet-sweet": {"camera_yaw_deg": -4.63, "warmup_decisions": 0},
    "center": {"camera_yaw_deg": 223.8, "warmup_decisions": 2},
    "twisty": {"camera_yaw_deg": 0.0, "warmup_decisions": 5},
    "double-time": {"camera_yaw_deg": 0.0, "warmup_decisions": 5},
}


def rotate_stick(row, yaw_rad):
    if abs(yaw_rad) < 1e-6:
        return row
    out = row.copy()
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    x, z = float(row[0]), float(row[1])
    out[0] = c * x - s * z
    out[1] = s * x + c * z
    return out


class DynamicCameraYawTracker:
    """Online closed-loop camera-yaw tracker driven by grounded RAM velocity vs. commanded stick.

    Compares Mario's measured horizontal velocity heading in world coordinates against the
    policy's commanded world-frame stick heading whenever Mario is grounded and moving cleanly,
    updating `yaw_rad` via a bounded exponential moving average to track dynamic SMG1/SMG2
    camera rotations on curved bridges and moving platforms.
    """

    def __init__(self, initial_yaw_deg: float = 0.0, gain: float = 0.20, max_step_deg: float = 8.0, min_speed: float = 2.5):
        self.yaw_rad = math.radians(float(initial_yaw_deg))
        self.gain = float(gain)
        self.max_step_rad = math.radians(float(max_step_deg))
        self.min_speed = float(min_speed)
        self.updates = 0

    def update(self, cmd_row: np.ndarray, vel_world: np.ndarray, grounded: bool) -> float:
        if not grounded:
            return self.yaw_rad
        cx, cz = float(cmd_row[0]), float(cmd_row[1])
        if cx * cx + cz * cz < 0.25:
            return self.yaw_rad
        vx, vz = float(vel_world[0]), float(vel_world[2])
        hspeed = math.hypot(vx, vz)
        if hspeed < self.min_speed:
            return self.yaw_rad
        # Stick (cx, cz) maps to world (+X, +Z) directly (forward is cz = -1 -> -Z).
        cmd_ang = math.atan2(cx, cz)
        meas_ang = math.atan2(vx, vz)
        err = math.atan2(math.sin(meas_ang - cmd_ang), math.cos(meas_ang - cmd_ang))
        # Reject sharp turnarounds (>75 deg) that reflect Mario's turning inertia rather than camera yaw.
        if abs(err) > math.radians(75.0):
            return self.yaw_rad
        step = max(-self.max_step_rad, min(self.max_step_rad, self.gain * err))
        self.yaw_rad = math.atan2(math.sin(self.yaw_rad + step), math.cos(self.yaw_rad + step))
        self.updates += 1
        return self.yaw_rad


class SigmaDeltaAnalogBridge:
    """2D first-order Sigma-Delta (PWM) modulator for continuous stick steering over digital WASD IPC.

    Converts any continuous stick vector (sx, sy) in [-1, 1]^2 (e.g. after sub-degree camera-yaw
    rotation such as -4.63 deg or from a `hybrid_continuous` policy) into per-tick quantized
    {-1, 0, +1}^2 directions whose running average converges to (sx, sy) with O(1/K) error.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)
        self.err_x = 0.0
        self.err_y = 0.0

    def reset(self) -> None:
        self.err_x = 0.0
        self.err_y = 0.0

    def quantize_row(self, row: np.ndarray) -> np.ndarray:
        out = row.copy()
        sx = float(np.clip(row[0], -1.0, 1.0))
        sy = float(np.clip(row[1], -1.0, 1.0))
        acc_x = self.err_x + sx
        acc_y = self.err_y + sy
        qx = 1.0 if acc_x >= self.threshold else (-1.0 if acc_x <= -self.threshold else 0.0)
        qy = 1.0 if acc_y >= self.threshold else (-1.0 if acc_y <= -self.threshold else 0.0)
        self.err_x = float(np.clip(acc_x - qx, -1.5, 1.5))
        self.err_y = float(np.clip(acc_y - qy, -1.5, 1.5))
        out[0] = qx
        out[1] = qy
        return out


def observation_from_game(mirror, rays_buf, game_pos_m, prev_pos_m, facing, sample, goal, dt, max_steps, mask,
                          velocity_facing=True, mask_clock=False):
    raw = mirror.observations[:1].copy()
    centre = game_pos_m + np.array([0.0, CENTER_OFFSET_Y, 0.0])
    velocity = (centre - prev_pos_m) / max(dt, 1.0 / 60.0) if prev_pos_m is not None else np.zeros(3)
    if velocity_facing:
        horiz = np.array([velocity[0], 0.0, velocity[2]])
        hspeed = float(np.linalg.norm(horiz))
        if hspeed > 0.25:
            facing = horiz / hspeed
    raw[0, 0:3] = centre / 50.0
    raw[0, 3:6] = velocity / 20.0
    raw[0, 9:12] = facing
    raw[0, 12] = 1.0 if sample.grounded else 0.0
    hp = sample.health if sample.health is not None else 3
    max_hp = sample.max_health if sample.max_health is not None else 3
    raw[0, 13] = hp / max(max_hp, 1)
    d = goal - centre  # uniform gravity: the tangent frame is the world frame (checked against the simulator)
    raw[0, 18:21] = d / 50.0
    raw[0, 21] = np.linalg.norm(d) / 100.0
    rays = mirror.raycast(body_rays(raw, T.RAYS), 12.0)
    if mask:
        raw[:, 14:17] = 0.0
        raw[:, 24:64] = 0.0
    seconds = (1.0 - raw[:, 17]) * max_steps / 30.0
    phase = [f(2 * math.pi * seconds / p) for p in T.PERIODS for f in (np.sin, np.cos)]
    features = np.concatenate([raw, np.clip(rays / 12.0, 0, 1), np.stack(phase, 1), (seconds / 60.0)[:, None]], axis=1)
    if mask_clock:
        features[:, 17] = 0.0
        features[:, 64 + len(T.RAYS):] = 0.0
    return features.astype(np.float32), centre, facing, velocity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--course", choices=("sweet-sweet", "twisty", "double-time", "center"), default="sweet-sweet",
                        help="retail Galaxy course and Dolphin savestate to run")
    parser.add_argument("--level", type=Path, help="level JSON the checkpoint was trained on (default: next to it)")
    parser.add_argument("--retail-physics", action="store_true",
                        help="use measured air and floor responses for Twisty, Sweet Sweet or Center")
    parser.add_argument("--calibrated-galaxy-air", action="store_true",
                        help="enable Dolphin-calibrated Galaxy air-spin brake, long-jump spin drive, and ledge-fall cap on the mirror")
    parser.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    parser.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    parser.add_argument("--dolphin", type=Path,
                        default=ROOT / "local_assets/dolphin_bridge/smg-rl-dolphin-2609a-native-win64/Dolphin.exe")
    parser.add_argument("--rom", type=Path, help="explicit path to SMG1 ISO/NKit (fallback: roms/ or --states)")
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="D3D")
    parser.add_argument("--max-decisions", type=int, default=1800)
    parser.add_argument("--sample", action="store_true", help="sample actions instead of greedy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-yaw-deg", type=float, default=None,
                        help="camera-relative stick rotation in degrees (default: per-course measured value)")
    parser.add_argument("--warmup-decisions", type=int, default=None,
                        help="idle Dolphin warmup decisions before closed-loop start (default: per-course measured value)")
    parser.add_argument("--pwm-analog", action="store_true",
                        help="use 2D Sigma-Delta PWM modulation for continuous sub-degree stick steering over digital WASD IPC")
    parser.add_argument("--dynamic-camera-yaw", action="store_true",
                        help="adapt camera_yaw_deg online from grounded Dolphin RAM velocity vs commanded stick heading")
    parser.add_argument("--legacy-adapter", action="store_true",
                        help="use fixed repeat/30 dt and stick-only facing instead of scene_frame dt and velocity-derived facing")
    parser.add_argument("--mirror-phase-steps", type=int, default=0,
                        help="advance both simulator mirrors by N idle steps to align platform phase")
    parser.add_argument("--align-grounded-start", action="store_true",
                        help="after phase pre-roll, settle both mirrors at the measured Dolphin start within 1 mm")
    parser.add_argument("--sync-mirror-scene-frame", action="store_true",
                        help="auto-advance obs mirror by initial.scene_frame // 2 simulator steps (60Hz -> 30Hz) plus --mirror-phase-steps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    T.MASK = bool(ck.get("mask_obs", False))
    mask_clock = bool(ck.get("mask_clock", False))
    T.AIR_CROUCH_MASK = crouch_masked_in_air(ck)
    if "actions" in ck and isinstance(ck["actions"], (list, np.ndarray)):
        T.ACTIONS = np.asarray(ck["actions"], dtype=np.float32)[:, :5]
        T.HOLD = np.asarray(ck.get("held_actions", ck["actions"]), dtype=np.float32)[:, :5]
    if ck.get("crouch_tap"):
        T.HOLD[:, 3] = 0.0
    repeat = int(ck.get("repeat", 2))
    hidden = ck["model"]["body.0.weight"].shape[0]
    model = T.Policy(T.FEATURE_DIM, len(T.ACTIONS), hidden)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(args.seed)

    config_file, slot, expected_stage, level_file, variant = COURSES[args.course]
    sys.path[:0] = [str(args.harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin
    from mario_rl import BatchEnv

    level = args.level or (ROOT / "levels" / level_file)
    if args.retail_physics or args.calibrated_galaxy_air:
        import tempfile
        from calibrate_retail_routes import calibrated
        if args.retail_physics and args.course == "double-time":
            parser.error("Double Time has no measured retail profile")
        lvl_obj = json.loads(Path(level).read_text(encoding="utf-8"))
        calibrated(lvl_obj, args.course, foot=args.retail_physics)
        profile_dir = tempfile.TemporaryDirectory(prefix="orbit_cal_")
        level = Path(profile_dir.name) / level_file
        level.write_text(json.dumps(lvl_obj), encoding="utf-8")
    goal = T.goal_position(level, variant)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    dolphin_path = args.dolphin
    if not dolphin_path.is_file():
        alt_dolphin = args.harness / ".local" / "native-dolphin" / "Dolphin.exe"
        if alt_dolphin.is_file():
            dolphin_path = alt_dolphin
    rom_path = args.rom
    if rom_path is None:
        cand_rom = ROOT / "roms" / ROMS[game_id]
        if cand_rom.is_file():
            rom_path = cand_rom
        else:
            nkit = args.states / ROMS[game_id]
            rom_path = nkit if nkit.is_file() else cand_rom
    cfg["paths"].update(dolphin=str(dolphin_path.resolve()), rom=str(rom_path.resolve()),
                        assets=str(args.states.resolve()),
                        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
                        runs=str(args.output.resolve().parent))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend=args.graphics,
                           startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot
    cal_defaults = COURSE_CALIBRATION.get(args.course, {"camera_yaw_deg": 0.0, "warmup_decisions": 0})
    camera_yaw_deg = cal_defaults["camera_yaw_deg"] if args.camera_yaw_deg is None else args.camera_yaw_deg
    warmup_decisions = cal_defaults["warmup_decisions"] if args.warmup_decisions is None else args.warmup_decisions
    result = {"kind": "closed_loop_dolphin", "retail_physics": args.retail_physics, "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "course": args.course,
              "mask_obs": T.MASK, "mask_clock": mask_clock, "repeat": repeat, "greedy": not args.sample,
              "camera_yaw_deg": camera_yaw_deg, "warmup_decisions": warmup_decisions,
              "pwm_analog": bool(args.pwm_analog),
              "dynamic_camera_yaw": bool(args.dynamic_camera_yaw),
              "legacy_adapter": args.legacy_adapter,
              "state_sha256": state_hash, "rows": []}
    dolphin = None
    try:
        dolphin = NativeDolphin(cfg)
        for _ in range(max(0, warmup_decisions) * repeat):
            dolphin.advance([])
        initial = dolphin.memory.sample()
        from center_course import CenterCourse
        course_goal = CenterCourse() if args.course == "center" else None
        if initial.stage != expected_stage:
            raise RuntimeError(f"Savestate must use {expected_stage}")
        result["initial"] = initial.to_dict()
        start_game = np.array(initial.position) / 100.0
        start_dist = float(np.linalg.norm(start_game + [0, CENTER_OFFSET_Y, 0] - goal))
        best_goal = start_dist
        yaw_rad = math.radians(camera_yaw_deg)
        yaw_tracker = DynamicCameraYawTracker(camera_yaw_deg) if args.dynamic_camera_yaw else None
        pwm = SigmaDeltaAnalogBridge() if args.pwm_analog else None
        sim_errs = []
        begin = time.perf_counter()
        with BatchEnv(level, variant=variant, num_envs=1, seed=0) as mirror, \
                BatchEnv(level, variant=variant, num_envs=1, seed=0) as diag_mirror:
            mirror.reset(seed=0)
            diag_mirror.reset(seed=0)
            idle_row = np.zeros((1, 5), dtype=np.float32)
            phase_steps = max(0, int(args.mirror_phase_steps) + (int(initial.scene_frame) // 2 if args.sync_mirror_scene_frame else 0))
            if args.retail_physics and args.sync_mirror_scene_frame:
                from calibrate_retail_routes import route_phase
                phase_steps = max(0, route_phase(args.course, initial.to_dict()) + args.mirror_phase_steps)
            if args.align_grounded_start:
                alignment = align_start(diag_mirror, initial.position, minimum_steps=phase_steps)
                phase_steps = alignment["steps"]
                result["start_alignment"] = alignment
            for _ in range(phase_steps):
                mirror.step(idle_row)
                if not args.align_grounded_start:
                    diag_mirror.step(idle_row)
            result["mirror_phase_steps"] = phase_steps
            rays_buf = None
            sample = initial
            prev_scene_frame = initial.scene_frame
            game_pos, prev, facing = start_game.copy(), None, np.array([0.0, 0.0, -1.0])
            dt_fixed = repeat / 30.0
            ended = None
            for i in range(args.max_decisions):
                if args.legacy_adapter or i == 0:
                    dt = dt_fixed
                else:
                    df = max(1, int(sample.scene_frame) - int(prev_scene_frame))
                    dt = df / 60.0
                prev_scene_frame = sample.scene_frame
                features, centre, facing, vel = observation_from_game(
                    mirror, rays_buf, game_pos, prev, facing, sample, goal, dt, max_steps, T.MASK,
                    velocity_facing=not args.legacy_adapter, mask_clock=mask_clock)
                with torch.no_grad():
                    logits, _ = model(torch.as_tensor(features))
                    a = int(torch.distributions.Categorical(logits=logits).sample() if args.sample else logits.argmax(-1))
                prev = centre
                if (args.legacy_adapter or float(np.linalg.norm([vel[0], vel[2]])) <= 0.25) and (abs(T.ACTIONS[a][0]) + abs(T.ACTIONS[a][1]) > 0):
                    h = np.array([T.ACTIONS[a][0], 0.0, T.ACTIONS[a][1]])
                    facing = h / np.linalg.norm(h)
                if yaw_tracker is not None:
                    yaw_rad = yaw_tracker.update(T.ACTIONS[a], vel, bool(sample.grounded))
                for k in range(repeat):
                    row = (T.ACTIONS if k == 0 else T.HOLD)[a].copy()
                    if T.AIR_CROUCH_MASK and not sample.grounded:  # crouch in the air is a ground pound in the game
                        row[3] = 0.0
                    dolphin_row = rotate_stick(row, yaw_rad)
                    if pwm is not None:
                        dolphin_row = pwm.quantize_row(dolphin_row)
                    dolphin.advance(controls(dolphin_row))
                    # Keep obs mirror alive at spawn so moving platforms & stage clock NEVER freeze!
                    mirror.step(idle_row)
                    diag_mirror.step(row[None])
                    sample = dolphin.memory.sample()
                    if course_goal and course_goal.update(sample.to_dict()):
                        break
                game_pos = np.array(sample.position) / 100.0
                sim_pos = diag_mirror.observations[0, 0:3] * 50.0
                sim_err = float(np.linalg.norm(sim_pos - (game_pos + [0, CENTER_OFFSET_Y, 0])))
                sim_errs.append(sim_err)
                distance = float(np.linalg.norm(game_pos + [0, CENTER_OFFSET_Y, 0] - goal))
                best_goal = min(best_goal, distance)
                result["rows"].append({"i": i, "a": a, "scene_frame": int(sample.scene_frame),
                                       "game_cm": [round(v, 1) for v in sample.position],
                                       "sim_cm": [round(float(v) * 100.0, 1) for v in sim_pos],
                                       "sim_vs_game_err_m": round(sim_err, 3),
                                       "vel_m_s": [round(float(v), 2) for v in vel],
                                       "grounded": sample.grounded, "health": sample.health, "dead": sample.dead,
                                       "complete": sample.complete, "goal_m": round(distance, 1)})
                if course_goal and course_goal.passed == len(course_goal.gates):
                    result["rows"][-1]["course_complete"] = True
                    ended = {"decision": i, "reason": "course_before_bowser"}
                    break
                if sample.complete:
                    ended = {"decision": i, "reason": "complete"}
                    break
                if sample.dead:
                    ended = {"decision": i, "reason": "dead"}
                    break
            result["end"] = ended or {"decision": args.max_decisions, "reason": "decision_limit"}
            result["start_goal_distance_m"] = round(start_dist, 2)
            result["best_goal_distance_m"] = round(best_goal, 2)
            result["max_progress_m"] = round(start_dist - best_goal, 2)
            result["mean_sim_vs_game_err_m"] = round(float(np.mean(sim_errs)), 3) if sim_errs else 0.0
            result["max_sim_vs_game_err_m"] = round(float(np.max(sim_errs)), 3) if sim_errs else 0.0
            if yaw_tracker is not None:
                result["final_camera_yaw_deg"] = round(math.degrees(yaw_rad), 2)
                result["yaw_tracker_updates"] = int(yaw_tracker.updates)
            result["wall_seconds"] = time.perf_counter() - begin
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        if args.retail_physics or args.calibrated_galaxy_air:
            profile_dir.cleanup()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"Wrote {args.output} decisions={len(result['rows'])} end={result.get('end')} "
          f"best_goal={result.get('best_goal_distance_m')}", flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
