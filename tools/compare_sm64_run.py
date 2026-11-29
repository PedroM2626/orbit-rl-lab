"""Measure aligned running, braking and jump inputs at the static TTC entrance."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest
from compare_sm64_jumps import ROOT
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.reference import SM64Reference


MEASURED_GROUND_RESPONSE = {
    "start_speed": 2.4,
    "drive": 9.9,
    "drag": 0.7,
    "coast_deceleration": 9.0,
    "brake_deceleration": 36.0,
    "brake_threshold": 4.8,
    "turn_speed": 6.0,
}

MEASURED_LONG_JUMP_RESPONSE = {
    "drive": 13.5,
    "coast_deceleration": 3.15,
    "limit_deceleration": 9.0,
    "forward_threshold": 14.4,
    "reverse_threshold": 4.8,
    "lateral_speed": 3.0,
}

MEASURED_BACKFLIP_RESPONSE = {
    **MEASURED_LONG_JUMP_RESPONSE,
    "limit_deceleration": 18.0,
    "forward_threshold": 9.6,
}

# `update_air_without_turn` for the single, double, triple and side-flip actions: 32 units/frame
# forward threshold with 1 unit/frame of drag, 16 units/frame backwards with 2.
MEASURED_JUMP_RESPONSE = {
    **MEASURED_LONG_JUMP_RESPONSE,
    "forward_threshold": 9.6,
    "reverse_limit_deceleration": 18.0,
}

MEASURED_AIR_WALL_REBOUND = {
    "min_impact_speed": 2.4,
    "full_impact_speed": 8.0,
    "full_alignment": 0.995,
    "full_speed": 4.8,
    "glancing_speed": 2.4,
}


def schedules(direction):
    run_and_brake = np.zeros((26, 5), np.float32)
    run_and_brake[:16, :2] = direction
    running_jump = np.zeros((40, 5), np.float32)
    running_jump[:, :2] = direction
    running_jump[10:14, 2] = 1
    long_jump = np.zeros((41, 5), np.float32)
    long_jump[:, :2] = direction
    long_jump[10:13, 3] = 1
    long_jump[11:13, 2] = 1
    return {
        "run_and_brake": run_and_brake,
        "running_jump": running_jump,
        "running_crouch_jump": long_jump,
    }


def flat_pad():
    return {
        "schema_version": 1,
        "id": "fidelity_pad",
        "name": "Flat measurement pad",
        "physics_profile": "mario64",
        "spawn": {"position": [0, 0.55, 0], "yaw": 0},
        "bounds": {"min": [-180, -20, -180], "max": [180, 40, 180]},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "variants": [{"id": "static"}],
        "default_variant": "static",
        "platforms": [{"id": "pad", "position": [0, -0.5, 0], "size": [220, 1, 220]}],
    }


def flat_schedules():
    for intensity, held in ((0.32, 47), (0.58, 61), (0.86, 73), (1.0, 80)):
        controls = np.zeros((held + 22, 5), np.float32)
        controls[:held, 1] = intensity
        yield f"straight_{intensity:.2f}", controls
    diagonal = np.zeros((76, 5), np.float32)
    diagonal[:54, :2] = [0.58, 0.58]
    yield "diagonal", diagonal
    for turn in ((0, 1), (-1, 0)):
        controls = np.zeros((86, 5), np.float32)
        controls[:32, 0] = 1
        controls[32:64, :2] = turn
        yield f"turn_to_{turn[0]}_{turn[1]}", controls
    backflip = np.zeros((75, 5), np.float32)
    backflip[:12, 3] = 1
    backflip[3:12, 2] = 1
    yield "standing_backflip", backflip
    yield from schedules([1, 0]).items()


def long_jump_schedules():
    for name, run_controls, run_stick, flight_stick, jump_hold in (
        ("short_run_forward", 8, 1.0, (1.0, 0.0), 2),
        ("forward", 10, 1.0, (1.0, 0.0), 2),
        ("fast_forward", 24, 1.0, (1.0, 0.0), 2),
        ("fast_takeoff", 40, 1.0, (1.0, 0.0), 2),
        ("partial_run", 32, 0.72, (1.0, 0.0), 2),
        ("neutral", 10, 1.0, (0.0, 0.0), 2),
        ("partial_forward", 10, 1.0, (0.58, 0.0), 2),
        ("reverse", 10, 1.0, (-1.0, 0.0), 2),
        ("side", 10, 1.0, (0.0, 0.8), 2),
        ("diagonal", 10, 1.0, (0.58, -0.58), 2),
        ("held_jump", 10, 1.0, (1.0, 0.0), 21),
        ("west_mixed", 16, 0.9, (0.43, 0.35), 1),
        ("high_speed_release", 60, 1.0, (0.0, 0.0), 1),
    ):
        takeoff = run_controls + 1
        controls = np.zeros((takeoff + 44, 5), np.float32)
        controls[: takeoff + 1, 0] = run_stick
        controls[run_controls : takeoff + 2, 3] = 1
        controls[takeoff : takeoff + jump_hold, 2] = 1
        controls[takeoff + 1 :, :2] = flight_stick
        if name == "west_mixed":
            controls[takeoff + 8 : takeoff + 17, :2] = [-0.7, 0.2]
            controls[takeoff + 17 :, :2] = 0
            controls[:, :2] *= -1
        yield f"long_jump_{name}", controls


def air_contact_schedules():
    for suffix, stick, hold in (
        ("tap", (0, 0), 1), ("held", (0, 0), 21), ("into_facing", (0, 0.7), 4),
        ("side", (0.6, 0), 4), ("backward", (0, -1), 4),
    ):
        controls = np.zeros((61, 5), np.float32)
        controls[3:6, 3] = 1
        controls[4:4 + hold, 2] = 1
        controls[5:, :2] = stick
        yield f"backflip_{suffix}", controls
    for suffix, stick in (
        ("head_on", (1, 0)), ("neutral_before_contact", (0, 0)), ("oblique", (0.85, 0.5)),
    ):
        controls = np.zeros((61, 5), np.float32)
        controls[:12, 0] = 1
        controls[10:13, 3] = 1
        controls[11:13, 2] = 1
        controls[12:, :2] = stick
        yield f"wall_{suffix}", controls


def jump_schedules():
    def inputs(run_controls, presses, total, *, run=(1.0, 0.0), flight=(1.0, 0.0)):
        controls = np.zeros((total, 5), np.float32)
        controls[:, :2] = flight
        controls[: run_controls + 1, :2] = run
        for first, held in presses:
            controls[first : first + held, 2] = 1
        return controls

    for held in (1, 4, 30):
        yield f"jump_standing_{held}", inputs(0, [(0, held)], 40, run=(0, 0), flight=(0, 0))
    for suffix, flight in (
        ("forward", (1.0, 0.0)), ("neutral", (0.0, 0.0)), ("reverse", (-1.0, 0.0)),
        ("side", (0.0, 0.8)), ("diagonal", (0.58, -0.58)),
    ):
        yield f"jump_running_{suffix}", inputs(16, [(16, 20)], 55, flight=flight)
    yield "jump_running_tap", inputs(16, [(16, 1)], 50)
    yield "jump_partial_stick", inputs(24, [(24, 6)], 62, run=(0.72, 0.0), flight=(0.43, 0.2))
    mixed = inputs(20, [(20, 9)], 60, flight=(0.6, 0.35))
    mixed[28:36, :2] = [-0.9, -0.2]
    mixed[36:, :2] = 0
    mixed[:, :2] *= -1
    yield "jump_west_mixed", mixed
    # The original needs one control of turnaround before A gives a side flip.
    yield "jump_side_flip", inputs(19, [(21, 4)], 70, flight=(-1.0, 0.0))
    yield "jump_reversal_same_control", inputs(20, [(21, 4)], 70, flight=(-1.0, 0.0))
    yield "jump_chain_to_triple", inputs(16, [(16, 12), (41, 12), (73, 12)], 120)
    yield "jump_chain_after_running", inputs(30, [(30, 20), (56, 3), (80, 20)], 125)


def sample(state, start):
    return {
        "position_offset_m": (np.asarray(state["position"]) - start["position"]).tolist(),
        "velocity_mps": state["velocity"],
        "native_grounded": state.get("grounded"),
        "reference_action": state.get("action"),
    }


def compare(level, rom, library, controls, *, reference_library=None):
    with SM64Reference(level, rom, "static", library=reference_library) as reference, BatchEnv(
        level, variant="static", library=library
    ) as simulator:
        neutral = np.zeros((1, 5), np.float32)
        for _ in range(120):
            simulator.step(neutral)
            reference.tick(neutral[0])
        starts = (simulator.state(), reference.state())
        if not starts[0]["grounded"] or abs(starts[1]["velocity"][1]) > .01:
            raise RuntimeError("Both controllers need a settled start")
        native, original = [], []
        for action in controls:
            simulator.step(action[None, :])
            reference_input = action.copy()
            reference_input[:2] *= -1
            states = (simulator.state(), reference.tick(reference_input))
            if (
                simulator.terminated[0] or simulator.truncated[0]
                or states[0]["deaths"] != starts[0]["deaths"]
                or any(row["health"] != start["health"] for row, start in zip(states, starts))
            ):
                raise RuntimeError("Damage or termination interrupted a trajectory")
            native.append(sample(states[0], starts[0]))
            original.append(sample(states[1], starts[1]))
        direction = controls[0, :2]
        if direction.any() and any(
            np.dot(np.asarray(rows[7]["position_offset_m"])[[0, 2]], direction) <= 0
            for rows in (native, original)
        ):
            raise RuntimeError("The controllers did not move along the requested world direction")
        reference_id = {"rom_sha1": reference.rom_sha1, "libsm64_sha256": digest(reference.library_path)}
    return native, original, reference_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument(
        "--physics-from", type=Path, help="Read player_physics and gravity from a level"
    )
    parser.add_argument(
        "--ground-response", action="store_true", help="Apply the calibrated ground response"
    )
    parser.add_argument(
        "--long-jump-response", action="store_true", help="Apply the calibrated long-jump response"
    )
    parser.add_argument(
        "--backflip-response", action="store_true", help="Apply the calibrated backflip response"
    )
    parser.add_argument(
        "--jump-response", action="store_true",
        help="Apply the source response to single, double, triple and side-flip jumps",
    )
    parser.add_argument(
        "--air-wall-rebound", action="store_true", help="Apply wall rebound during calibrated long jumps"
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--flat-matrix", action="store_true", help="Use an authored flat pad and expanded inputs"
    )
    suite.add_argument(
        "--long-jump-matrix", action="store_true", help="Use the flat pad and vary long-jump inputs"
    )
    suite.add_argument(
        "--air-contact-matrix", action="store_true", help="Test backflips on the pad and long jumps into an authored wall"
    )
    suite.add_argument(
        "--jump-matrix", action="store_true", help="Use the flat pad and vary the ordinary jumps"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    if args.air_wall_rebound and not args.long_jump_response:
        parser.error("--air-wall-rebound requires --long-jump-response")
    level = ROOT / "levels/ttc_sm64_static.json"
    use_pad = (
        args.flat_matrix or args.long_jump_matrix or args.air_contact_matrix or args.jump_matrix
    )
    library = _find_library(args.native_library)
    responses = {
        name: parameters for name, parameters, enabled in (
            ("ground_response", MEASURED_GROUND_RESPONSE, args.ground_response),
            ("long_jump_response", MEASURED_LONG_JUMP_RESPONSE, args.long_jump_response),
            ("backflip_response", MEASURED_BACKFLIP_RESPONSE, args.backflip_response),
            ("jump_response", MEASURED_JUMP_RESPONSE, args.jump_response),
            ("air_wall_rebound", MEASURED_AIR_WALL_REBOUND, args.air_wall_rebound),
        ) if enabled
    }
    report = {
        "native_sha256": digest(library),
        "settle_controls": 120,
        "control_rate_hz": 30,
        "reference_stick_multiplier": [-1, -1],
        "results": [],
    }
    with TemporaryDirectory(prefix="mario-rl-ground-") as temporary:
        wall_level = None
        if use_pad or args.physics_from or responses:
            document = flat_pad() if use_pad else json.loads(level.read_bytes())
            if args.physics_from:
                parameters = json.loads(args.physics_from.read_bytes())
                document["player_physics"] = parameters["player_physics"]
                document["gravity"] = parameters["gravity"]
                report["physics_from_sha256"] = digest(args.physics_from)
            if responses:
                document["player_physics"] = {
                    **(document.get("player_physics") or {}),
                    **responses,
                }
            level = Path(temporary) / "level.json"
            level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf8")
            report["ground_response"] = (document.get("player_physics") or {}).get("ground_response")
            report.update(responses)
            if args.air_contact_matrix:
                wall = {"id": "wall", "position": [6.75, 3, 0], "size": [0.5, 6, 40]}
                document["platforms"].append(wall)
                wall_level = Path(temporary) / "wall.json"
                wall_level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf8")
                report["authored_wall_level_sha256"] = digest(wall_level)
        report["level_sha256"] = digest(level)
        report["geometry"] = "authored flat pad" if use_pad else "TTC static entrance"
        if args.air_contact_matrix:
            cases = air_contact_schedules()
        elif args.long_jump_matrix:
            cases = long_jump_schedules()
        elif args.flat_matrix:
            cases = flat_schedules()
        elif args.jump_matrix:
            cases = jump_schedules()
        else:
            cases = (
                (name, controls)
                for direction in ([1, 0], [0, 1])
                for name, controls in schedules(direction).items()
            )
        for name, controls in cases:
            case_level = wall_level if wall_level is not None and name.startswith("wall_") else level
            native, original, reference_id = compare(
                case_level, args.rom, library, controls, reference_library=args.reference_library
            )
            report.update(reference_id)
            report["results"].append({
                "case": name, "direction": controls[0, :2].tolist(), "actions": controls.tolist(),
                "simulator": native, "libsm64": original,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
