"""Measure simulator and Dolphin traces using an isolated profile.

Requires the author's smg-rl checkout, its native Dolphin build and Windows
client dependencies. Wii controls are camera-relative. Simulator controls are
world-relative.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COURSES = {
    "sweet-sweet": (
        "motor8-smg1.yaml", 1, "BeltConveyerExGalaxy",
        "sweet_sweet_original.json", "scenario_1",
    ),
    "center": (
        "smg1-center-validation.yaml", 3, "KoopaBattleVs3Galaxy",
        "center_of_the_universe_original.json", "course_before_bowser",
    ),
    "twisty": (
        "motor8-smg2.yaml", 1, "SecretAthleticGalaxy",
        "twisty_trials_original.json", "spinning_spinning",
    ),
    "double-time": (
        "double-time-bbf-start-20261110.yaml", 3, "SecretAthleticGalaxy",
        "twisty_trials_original.json", "double_time",
    ),
}
ROMS = {
    "RMGE01": "Super Mario Galaxy (USA) (En,Fr,Es).nkit.iso",
    "SB4E01": "Super Mario Galaxy 2 (USA) (En,Fr,Es).nkit.iso",
}
MEASURED_GALAXY_GROUND_RESPONSE = {
    "start_speed": 0.0,
    "drive": 15.6,
    "drag": 0.28,
    "coast_deceleration": 9.0,
    "brake_deceleration": 36.0,
    "brake_threshold": 4.8,
    "turn_speed": 6.0,
    "activation": {
        "delay": 0.061,
        "rise_time": 0.139,
        "release_controls": 1,
        "release_drag": 6.4,
    },
}
MEASURED_STATIONARY_JUMP = {
    "launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2.0,
}
MEASURED_RUNNING_JUMP = {
    "vertical": MEASURED_STATIONARY_JUMP,
    "drive_acceleration": 4.68,
    "drive_drag": 0.2,
    "release_drive_frames": 2,
    "coast_frames": 10,
    "release_speed_multiplier": 0.98,
}


def controls(action):
    x, z, jump, crouch, spin = action
    names = []
    if x > 0.1:
        names.append("d")
    if x < -0.1:
        names.append("a")
    if z > 0.1:
        names.append("s")
    if z < -0.1:
        names.append("w")
    if jump > 0.5:
        names.append("jump")
    if crouch > 0.5:
        names.append("crouch")
    if spin > 0.5:
        names.append("spin")
    return tuple(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, default=ROOT / "local_assets/smg_rl")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "local_assets/dolphin_bridge/manifest.json",
    )
    parser.add_argument(
        "--states",
        type=Path,
        default=Path(os.environ.get("APPDATA", "")) / "Dolphin Emulator/StateSaves",
    )
    parser.add_argument(
        "--rom",
        type=Path,
        help="Override the local disc image selected by the course",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/dolphin_compare/probe.json"
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--frames-per-decision", type=int, default=12)
    parser.add_argument("--settle-decisions", type=int, default=5)
    parser.add_argument("--move-decisions", type=int, help="Release the stick after this many decisions")
    parser.add_argument("--jump-decision", type=int, default=7)
    parser.add_argument("--jump-hold", type=int, default=3, help="Number of decisions to hold jump")
    parser.add_argument("--no-jump", action="store_true")
    parser.add_argument("--ground-response", action="store_true", help="Use the calibrated ground response")
    parser.add_argument("--stationary-jump-response", action="store_true", help="Use the calibrated jump from rest")
    parser.add_argument("--running-jump-response", action="store_true", help="Use the calibrated forward running jump")
    parser.add_argument("--course", choices=COURSES, default="sweet-sweet")
    parser.add_argument("--slot", type=int, help="Override the course's default slot")
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="Vulkan")
    parser.add_argument(
        "--world-heading", type=float, nargs=2, metavar=("X", "Z"),
        help="Native world heading for the Dolphin forward input",
    )
    args = parser.parse_args()
    config_file, default_slot, expected_stage, level_file, variant = COURSES[args.course]
    slot = default_slot if args.slot is None else args.slot
    if args.steps < 1 or args.jump_hold < 1 or not 1 <= slot <= 4:
        parser.error("Use positive step and jump-hold counts and slot 1..4")
    if args.frames_per_decision < 2 or args.frames_per_decision % 2:
        parser.error("Frames per decision must be a positive even number for 60 Hz to 30 Hz pairing")
    if args.settle_decisions < 0 or (args.move_decisions is not None and args.move_decisions < 1):
        parser.error("Use a nonnegative settle count and a positive movement count")
    steps_per_decision = args.frames_per_decision // 2
    heading = np.array(args.world_heading if args.world_heading is not None else [0, -1])
    magnitude = np.hypot(*heading)
    if not np.isfinite(magnitude) or magnitude == 0:
        parser.error("World heading must be finite and nonzero")
    heading = heading / magnitude
    sys.path[:0] = [str(args.harness.resolve() / "src"), str(ROOT / "python")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin
    from mario_rl import BatchEnv

    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    expected_scenario = cfg["variations"][0]["scenario"]
    rom = args.rom or ROOT / "roms" / ROMS[game_id]
    manifest = json.loads(args.manifest.read_text())
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    level = ROOT / "levels" / level_file
    cfg["paths"].update(
        dolphin=manifest["executable"],
        rom=str(rom.resolve()),
        assets=str(args.states.resolve()),
        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
        runs=str(args.output.resolve().parent),
    )
    cfg["parallel"].update(
        hidden=True,
        quiet_ui=True,
        frame_skip=args.frames_per_decision,
        graphics_backend=args.graphics,
        startup_timeout=35,
        timeout=30,
    )
    cfg["variations"][0]["start_slot"] = slot
    result = {
        "scope": "same input timing; Dolphin camera-relative and native world-relative",
        "game_id": game_id,
        "slot": slot,
        "state_sha256": state_hash,
        "frames_per_decision": args.frames_per_decision,
        "sim_steps_per_decision": steps_per_decision,
        "settle_decisions": args.settle_decisions,
        "move_decisions": args.move_decisions,
        "jump_decision": None if args.no_jump else args.jump_decision,
        "jump_hold": None if args.no_jump else args.jump_hold,
        "native_forward_heading": heading.tolist(),
        "samples": [],
        "level_sha256": hashlib.sha256(level.read_bytes()).hexdigest(),
        "variant": variant,
        "expected_scenario": expected_scenario,
        "dolphin_archive_sha256": manifest["sha256"],
        "graphics": args.graphics,
    }
    try:
        result["harness_commit"] = subprocess.check_output(
            ["git", "-C", str(args.harness.resolve()), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        result["harness_commit"] = None
    dolphin = None
    temp = None
    try:
        responses = {}
        if args.ground_response:
            responses["ground_response"] = MEASURED_GALAXY_GROUND_RESPONSE
        if args.stationary_jump_response:
            responses["stationary_jump_response"] = MEASURED_STATIONARY_JUMP
        if args.running_jump_response:
            responses["running_jump_response"] = MEASURED_RUNNING_JUMP
        if responses:
            temp = TemporaryDirectory(prefix="mario-rl-dolphin-")
            document = json.loads(level.read_bytes())
            document["player_physics"] = {
                **(document.get("player_physics") or {}),
                **responses,
            }
            level = Path(temp.name) / level.name
            level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
            result["simulation_level_sha256"] = hashlib.sha256(level.read_bytes()).hexdigest()
            result.update(responses)
        print("Starting isolated, hidden Dolphin worker", flush=True)
        dolphin = NativeDolphin(cfg)
        # The worker boots directly from the pinned slot. A second immediate
        # reload is unnecessary and can race asynchronous renderer startup.
        initial = dolphin.memory.sample()
        result["initial"] = initial.to_dict()
        print(json.dumps(result["initial"]), flush=True)
        if initial.stage != expected_stage or initial.scenario != expected_scenario:
            raise RuntimeError(f"Savestate must use {expected_stage} scenario {expected_scenario}")
        with BatchEnv(level, variant=variant) as sim:
            result["native_library_sha256"] = hashlib.sha256(
                sim.library_path.read_bytes()
            ).hexdigest()
            start_sim = np.array(sim.state()["position"])
            start_game = np.array(initial.position) / 100
            game_seconds = sim_seconds = 0.0
            begin = time.perf_counter()
            for i in range(args.steps):
                movement_index = i - args.settle_decisions
                moving = movement_index >= 0 and (
                    args.move_decisions is None or movement_index < args.move_decisions
                )
                action = np.array(
                    [
                        0,
                        -float(moving),
                        float(not args.no_jump and args.jump_decision <= i < args.jump_decision + args.jump_hold),
                        0,
                        0,
                    ],
                    np.float32,
                )
                native_action = action.copy()
                if moving:
                    native_action[:2] = heading
                tick = time.perf_counter()
                dolphin.advance(controls(action))
                sample = dolphin.memory.sample()
                game_seconds += time.perf_counter() - tick
                tick = time.perf_counter()
                for _ in range(steps_per_decision):
                    sim.step(native_action[None, :])
                state = sim.state()
                sim_seconds += time.perf_counter() - tick
                game_delta = np.array(sample.position) / 100 - start_game
                sim_delta = np.array(state["position"]) - start_sim
                result["samples"].append(
                    {
                        "decision": i,
                        "action": action.tolist(),
                        "native_action": native_action.tolist(),
                        "game": sample.to_dict(),
                        "sim": state,
                        "displacement_difference_m": float(
                            np.linalg.norm(game_delta - sim_delta)
                        ),
                    }
                )
                if (
                    sample.dead
                    or sample.complete
                    or state["terminated"]
                    or state["truncated"]
                ):
                    break
            result["seconds"] = time.perf_counter() - begin
            result["decisions_per_second"] = len(result["samples"]) / result["seconds"]
            result["dolphin_decisions_per_second"] = (
                len(result["samples"]) / game_seconds
            )
            result["sim_actions_per_second"] = steps_per_decision * len(result["samples"]) / sim_seconds
            result["bridge"] = dolphin.bridge.diagnostics()
            import cv2

            image_path = args.output.with_suffix(".png")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_path), dolphin.last_image)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        if temp is not None:
            temp.cleanup()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
