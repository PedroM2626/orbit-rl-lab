"""Compare neutral lava boosts on the volcano's static floor with libsm64."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest

ROOT = Path(__file__).resolve().parents[1]
LEVEL = ROOT / "levels/sm64_lll_volcano_original.json"
SPAWN = {"position": [0.0, 5.45, 0.0], "yaw": 0.0}
MAX_CONTROLS = 180
STEER_CONTROLS = 24
DIAGONAL = 2 ** -0.5

sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.build import native_build_target
from mario_rl.env import _find_library
from mario_rl.reference import SM64Reference


def native_trace(level, library, idle):
    with BatchEnv(level, variant="static", num_envs=1, seed=0, library=library) as env:
        trace = [env.state()]
        for _ in range(MAX_CONTROLS):
            env.step(idle)
            trace.append(env.state())
            if env.terminated[0] or env.truncated[0]:
                break
    return trace


def boosts(trace):
    """Pick out the first two complete flights, including the floor contact at the end."""
    height = np.array([frame["position"][1] for frame in trace])
    velocity = np.array([frame["velocity"][1] for frame in trace])
    flights = []
    for launch in np.flatnonzero(np.diff(height) > 0.8) + 1:
        if velocity[launch] < 24.0:
            continue
        floor = height[launch - 1]
        contacts = np.flatnonzero(height[launch:] <= floor + 0.001)
        if not len(contacts):
            continue
        contact = launch + contacts[0]
        flights.append((int(launch), int(contact), height[launch:contact + 1] - floor, velocity[launch:contact + 1]))
        if len(flights) == 2:
            return flights
    raise RuntimeError("Expected two complete lava boosts before the episode ended")


def compare_flight(native, reference):
    launch, contact, height, velocity = native
    ref_launch, ref_contact, ref_height, ref_velocity = reference
    # The landing frame can install the next launch velocity. Compare airborne velocity up to contact.
    paired = min(len(height), len(ref_height)) - 1
    return {
        "launch_control": {"simulator": launch, "libsm64": ref_launch},
        "floor_contact_control": {"simulator": contact, "libsm64": ref_contact},
        "peak_rise_m": {"simulator": float(height.max()), "libsm64": float(ref_height.max())},
        "paired_airborne_controls": paired,
        "max_aligned_height_error_m": float(np.max(np.abs(height[:paired] - ref_height[:paired]))),
        "max_aligned_vertical_speed_error_m_s": float(np.max(np.abs(velocity[:paired] - ref_velocity[:paired]))),
        "contact_vertical_speed_m_s": {"simulator": float(velocity[-1]), "libsm64": float(ref_velocity[-1])},
    }


def compare_steering(level, library, reference, idle, launch, ref_launch):
    cases = {"forward": (0, 1), "half_forward": (0, 0.5), "side": (1, 0),
             "diagonal": (DIAGONAL, DIAGONAL)}
    result = {}
    with BatchEnv(level, variant="static", num_envs=1, seed=0, library=library) as env:
        for name, (x, z) in cases.items():
            env.reset(seed=0)
            reference.reset()
            for _ in range(launch):
                env.step(idle)
            for _ in range(ref_launch):
                reference.tick(idle[0])
            start = env.state()
            ref_start = reference.state()
            if abs(start["velocity"][1] - ref_start["velocity"][1]) > 0.01:
                raise RuntimeError("The steering traces did not start at the same boost phase")

            action = np.array([[x, z, 0, 0, 0]], dtype=np.float32)
            ref_action = np.array([-x, -z, 0, 0, 0], dtype=np.float32)
            errors = []
            for _ in range(STEER_CONTROLS):
                env.step(action)
                native = np.subtract(env.state()["position"], start["position"])
                original = np.subtract(reference.tick(ref_action)["position"], ref_start["position"])
                errors.append(float(np.linalg.norm((native - original)[[0, 2]])))
            result[name] = {
                "simulator_stick": [x, z],
                "controls_after_lift_off": STEER_CONTROLS,
                "max_horizontal_error_m": max(errors),
                "final_offset_m": {"simulator": native.tolist(), "libsm64": original.tolist()},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")

    library = _find_library(args.native_library)
    document = json.loads(LEVEL.read_text(encoding="utf-8"))
    document["spawn"] = SPAWN
    document["meshes"] = [mesh for mesh in document["meshes"] if not mesh.get("motion")]
    document["hazards"] = []
    idle = np.zeros((1, 5), dtype=np.float32)
    with TemporaryDirectory(prefix="mario-rl-lava-") as directory:
        level = Path(directory) / "volcano_static.json"
        level.write_text(json.dumps(document), encoding="utf-8")
        native = native_trace(level, library, idle)
        with SM64Reference(level, args.rom, "static", library=args.reference_library) as reference:
            original = [reference.state()]
            original.extend(reference.tick(idle[0]) for _ in range(MAX_CONTROLS))
            reference_library = reference.library_path
            rom_sha1 = reference.rom_sha1
            native_flights, reference_flights = boosts(native), boosts(original)
            steering = compare_steering(level, library, reference, idle,
                                        native_flights[0][0], reference_flights[0][0])

    report = {
        "kind": "n64_volcano_static_lava_comparison",
        "level": LEVEL.relative_to(ROOT).as_posix(),
        "level_sha256": digest(LEVEL),
        "rom_sha1": rom_sha1,
        "native_target": native_build_target(library),
        "native_library_sha256": digest(library),
        "reference_library_sha256": digest(reference_library),
        "control_rate_hz": 30,
        "spawn": SPAWN,
        "scenario": "Static lava floor with neutral and held-stick trials, aligned at lift-off.",
        "flights": [compare_flight(a, b) for a, b in zip(native_flights, reference_flights)],
        "steering": steering,
        "simulator_health_changes": [[i, state["health"]] for i, state in enumerate(native[1:], 1)
                                     if state["health"] != native[i - 1]["health"]],
        "libsm64_health_raw": [state["health_raw"] for state in original],
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
