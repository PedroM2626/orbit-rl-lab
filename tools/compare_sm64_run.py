"""Measure aligned running, braking and jump inputs at the static TTC entrance."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_metadata import digest
from compare_sm64_jumps import ROOT
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.reference import SM64Reference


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


def sample(state, start):
    return {
        "position_offset_m": (np.asarray(state["position"]) - start["position"]).tolist(),
        "velocity_mps": state["velocity"],
        "native_grounded": state.get("grounded"),
        "reference_action": state.get("action"),
    }


def compare(level, rom, library, controls):
    with SM64Reference(level, rom, "static") as reference, BatchEnv(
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
        if any(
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    level = ROOT / "levels/ttc_sm64_static.json"
    library = _find_library(args.native_library)
    report = {
        "level_sha256": digest(level),
        "native_sha256": digest(library),
        "settle_controls": 120,
        "control_rate_hz": 30,
        "reference_stick_multiplier": [-1, -1],
        "results": [],
    }
    for direction in ([1, 0], [0, 1]):
        for name, controls in schedules(direction).items():
            native, original, reference_id = compare(level, args.rom, library, controls)
            report.update(reference_id)
            report["results"].append({
                "case": name, "direction": direction, "actions": controls.tolist(),
                "simulator": native, "libsm64": original,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
