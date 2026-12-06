"""Replay a recorded Dolphin scenario (dolphin_scenario.py) in the simulator and print both side by side.

  python tools/dolphin_scenario_compare.py CAPTURE.json [--library LIB] [--world-heading X Z] [--from N --to M]
"""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from compare_dolphin import COURSES  # noqa: E402
from mario_rl import BatchEnv  # noqa: E402

HEADING = np.array([0.0, -1.0])


def align_capture(capture):
    """Keep every second Wii frame when each input lasts a whole native control."""
    frames = capture.get("frames_per_decision", 2)
    if frames == 2:
        return capture
    if frames != 1:
        raise ValueError(f"Unsupported Dolphin frames_per_decision: {frames}")
    samples = capture["samples"]
    if len(samples) % 2 or any(a["keys"] != b["keys"] for a, b in zip(samples[::2], samples[1::2])):
        raise ValueError("A 60 Hz capture must hold the same inputs across each pair of Wii frames")
    aligned = {**capture, "frames_per_decision": 2, "samples": samples[1::2]}
    if "phases" in capture:
        aligned["phases"] = [[sum(1 for _ in group), keys]
                             for keys, group in groupby(aligned["samples"], key=lambda row: row["keys"])]
    return aligned


def match_sweet_conveyor_phase(document, capture, variant):
    """Initialize the six entrance actors for this paired comparison only."""
    if capture["course"] != "sweet-sweet" or not capture["samples"]:
        raise ValueError("Conveyor matching requires a Sweet Sweet capture")
    measured = capture["samples"][0].get("sweet_conveyors")
    if not measured or len(measured) != 6 or any(row["clipped"] for row in measured):
        raise ValueError("Capture the six visible actors with --read-sweet-conveyors")
    first_z = {round(row["start_coordinate_cm"]): row["position_cm"][2] * .01 for row in measured}
    time_scale = next((v.get("time_scale", 1.0) for v in document.get("variants", [])
                       if v["id"] == variant), 1.0)
    motions = [m["motion"] for m in document.get("meshes", [])
               if m["id"].startswith("holebeltconveyerparts")
               and m.get("motion", {}).get("path")
               and m["motion"]["path"][0] == [-.3, -1.5, -93.75]]
    if (len(motions) != 6 or {round(m["path_phase"] * 100) for m in motions} != set(first_z)
            or any(m["path_offset"] != [0, 0, 0] or not m["path_loop"] for m in motions)):
        raise ValueError("Import the default-scale Sweet Sweet course with --source-sweet-entrance-rail")
    for motion in motions:
        initial = round(motion["path_phase"] * 100)
        length = math.dist(motion["path"][0], motion["path"][-1])
        first_step = motion["path_speed"] * time_scale / 30
        motion["path_phase"] = (first_z[initial] - motion["path"][0][2] - first_step) % length


def action(keys, heading=HEADING, *, stick_amplitude=1.0):
    x = z = 0.0
    if "d" in keys:
        x += 1
    if "a" in keys:
        x -= 1
    if "s" in keys:
        z += 1
    if "w" in keys:
        z -= 1
    if stick_amplitude != 1.0:
        scale = stick_amplitude / max(1.0, math.hypot(x, z))
        x *= scale
        z *= scale
    forward_x, forward_z = heading
    world_x = -forward_z * x - forward_x * z
    world_z = forward_x * x - forward_z * z
    return np.array([world_x, world_z, float("jump" in keys), float("crouch" in keys), float("spin" in keys)], np.float32)


def simulate(capture, level=None, variant=None, library=None, physics=None, *, heading=HEADING,
             stick_amplitude=None, match_sweet_conveyors=False):
    capture = align_capture(capture)
    if stick_amplitude is None:
        if capture.get("stick_binding_scale", 1.0) != 1.0:
            raise ValueError("A partial-stick capture requires an explicit simulator stick amplitude")
        stick_amplitude = 1.0
    if not 0.0 <= stick_amplitude <= 1.0:
        raise ValueError("Simulator stick amplitude must be between 0 and 1")
    config = COURSES[capture["course"]]
    level = Path(level) if level else ROOT / "levels" / config[3]
    variant = variant or config[4]
    document = None
    if physics is not None or match_sweet_conveyors:
        import tempfile
        document = json.loads(level.read_text(encoding="utf-8-sig"))
        if physics is not None:
            document["player_physics"] = physics(document.get("player_physics") or {})
        if match_sweet_conveyors:
            match_sweet_conveyor_phase(document, capture, variant)
        directory = tempfile.TemporaryDirectory()
        level = Path(directory.name) / "level.json"
        level.write_text(json.dumps(document), encoding="utf-8")
    rows = []
    with BatchEnv(level, variant=variant, library=library) as env:
        env.reset(0)
        start = np.array(env.state()["position"]) * 100
        for sample in capture["samples"]:
            env.step(action(sample["keys"], heading, stick_amplitude=stick_amplitude)[None])
            state = env.state()
            rows.append(np.array(state["position"]) * 100 - start)
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--level", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--physics", help="JSON merged into the level's player_physics")
    parser.add_argument("--world-heading", type=float, nargs=2, default=HEADING, metavar=("X", "Z"),
                        help="World X/Z direction of forward in the recorded camera view (default: 0 -1)")
    parser.add_argument("--stick-amplitude", type=float,
                        help="Use this simulator stick amplitude independently of the Dolphin binding multiplier")
    parser.add_argument("--galaxy", action="store_true", help="Merge the figures of tools/galaxy_responses.py")
    parser.add_argument("--match-sweet-conveyor-phase", action="store_true",
                        help="Initialize Sweet Sweet's entrance conveyor phase from the capture")
    parser.add_argument("--from", dest="first", type=int, default=0)
    parser.add_argument("--to", dest="last", type=int, default=10 ** 6)
    args = parser.parse_args()
    magnitude = math.hypot(*args.world_heading)
    if not math.isfinite(magnitude) or magnitude == 0:
        parser.error("World heading must be finite and nonzero")
    heading = np.asarray(args.world_heading) / magnitude
    try:
        capture = align_capture(json.loads(args.capture.read_text(encoding="utf-8")))
    except ValueError as exc:
        parser.error(str(exc))
    samples = capture["samples"]
    if not samples:
        parser.error("Capture has no movement samples")
    if args.stick_amplitude is None and capture.get("stick_binding_scale", 1.0) != 1.0:
        parser.error("--stick-amplitude is required for a partial-stick capture")
    if args.stick_amplitude is not None and not 0.0 <= args.stick_amplitude <= 1.0:
        parser.error("--stick-amplitude must be between 0 and 1")
    extra = json.loads(args.physics) if args.physics else None
    if args.galaxy:
        from galaxy_responses import COURSE_RESPONSES
        extra = {**COURSE_RESPONSES, **(extra or {})}
    try:
        ours = simulate(capture, args.level, args.variant, args.library,
                        (lambda base: {**base, **extra}) if extra else None, heading=heading,
                        stick_amplitude=args.stick_amplitude,
                        match_sweet_conveyors=args.match_sweet_conveyor_phase)
    except ValueError as exc:
        parser.error(str(exc))
    # Align both trajectories at the last sample before movement, after the idle settling.
    idle = next((i for i, sample in enumerate(samples) if sample["keys"]), 1)
    game = np.array([sample["position_cm"] for sample in samples])
    if idle:
        game = game - game[idle - 1]
        ours = ours - ours[idle - 1]
    print("decision keys             dolphin y / h        simulator y / h       3D error (cm)")
    for i, sample in enumerate(samples[args.first:args.last], args.first):
        p = game[i]
        q = ours[i]
        print(f"{i:4d} {','.join(sample['keys']):18s} {p[1]:8.1f} {math.hypot(p[0], p[2]):8.1f}   "
              f"{q[1]:8.1f} {math.hypot(q[0], q[2]):8.1f} {np.linalg.norm(q - p):14.1f}")


if __name__ == "__main__":
    main()
