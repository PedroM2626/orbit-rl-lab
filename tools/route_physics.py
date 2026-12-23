"""Measure simulator error along whole recorded Dolphin routes.

Input traces come from tools/dolphin_telemetry.py. Every stride the simulator
starts from the pose, velocity and contact the game had, then runs freely with
the recorded buttons. Errors are reported by movement phase and horizon.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from dolphin_telemetry import cross, dot, mechanism_phase, unit, world_direction  # noqa: E402

LEVELS = {
    "sweet-sweet": ("sweet_sweet_original", "scenario_1"),
    "twisty": ("twisty_trials_original", "spinning_spinning"),
    "center": ("center_of_the_universe_original", "course_before_bowser"),
}
HORIZONS = (1, 5, 15, 30)
SPEED = 0.6  # units per 60 Hz frame to metres per second


def load(path, limit=None):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    return rows[:limit]


def tangent(up):
    """Axes the simulator reads stick actions in."""
    reference = (1., 0., 0.) if abs(up[0]) < 0.95 else (0., 0., 1.)
    x = unit([r - u * dot(reference, up) for r, u in zip(reference, up)])
    return x, unit(cross(x, up))


def samples(rows):
    """Simulator controls, with cutscenes and teleports marked."""
    result = []
    for row, after in zip(rows, rows[1:] + rows[-1:]):
        keys = after["keys"]
        up = unit([-g for g in row["gravity"]])
        heading = world_direction(row, keys)
        moved = math.dist(row["position"], after["position"]) / 100
        axes = tangent(up)
        # Scripted motion moves Mario without a matching actor velocity.
        speed = math.hypot(*row["velocity"]) * SPEED / 30
        result.append(dict(
            feet=[p / 100 for p in row["position"]],
            velocity=[v * SPEED for v in row["velocity"]], up=up, grounded=row["grounded"],
            action=[dot(heading, axes[0]), dot(heading, axes[1]), float("jump" in keys), float("crouch" in keys),
                    float("spin" in keys)],
            health=row.get("health"),
            skip=row["grounded"] is None or moved > max(1.5, 3 * speed)))
    return result


def run(probe, level, variant, data, preroll=1, stride=5, horizons=HORIZONS):
    command = [str(probe), str(level), variant, str(preroll), str(stride), *map(str, horizons)]
    done = subprocess.run(command, input=json.dumps(data), capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    return [json.loads(line) for line in done.stdout.splitlines()]


def phases(rows):
    """Name the movement each sample starts in, from contact and recent buttons."""
    names = []
    spin = 99
    crouched = jumped = False
    previous = []
    for row, after in zip(rows, rows[1:] + rows[-1:]):
        keys = after["keys"]
        if "spin" in keys and "spin" not in previous:
            spin = 0
        if row["grounded"]:
            jumped = False
            name = "ground spin" if spin < 18 else "run" if math.hypot(*row["velocity"]) > 1 else "stand"
            if "jump" in keys and "jump" not in previous:
                jumped, crouched = True, "crouch" in keys
        else:
            name = ("air spin" if spin < 18 else "long jump" if jumped and crouched else
                    "jump" if jumped else "fall")
        names.append(name)
        spin += 1
        previous = keys
    return names


def summary(rows, records):
    names = phases(rows)
    table = {}
    for record in records:
        for error in record["errors"]:
            size = math.hypot(*error["position"])
            for key in ("all", names[record["index"]]):
                table.setdefault(key, {}).setdefault(error["steps"], []).append(size)
    return {name: {steps: dict(count=len(v), median_m=round(float(np.median(v)), 4),
                               p90_m=round(float(np.percentile(v, 90)), 4), mean_m=round(float(np.mean(v)), 4))
                   for steps, v in sorted(by.items())} for name, by in sorted(table.items())}


def show(title, table):
    print(title)
    steps = sorted(table["all"])
    print(f"  {'phase':12s}{'n':>5s}  " + "  ".join(f"{'%d steps' % s:>15s}" for s in steps))
    for name, by in table.items():
        print(f"  {name:12s}{by[steps[0]]['count']:5d}  " + "  ".join(
            f"{by[s]['median_m']:7.3f}/{by[s]['p90_m']:7.3f}" for s in steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=LEVELS)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--probe", type=Path, default=ROOT / "target/route/release/examples/probe_dynamics.exe")
    parser.add_argument("--level", type=Path, help="Use another level file, such as a calibration candidate")
    parser.add_argument("--preroll", type=int, help="Mechanism steps before the first sample. "
                        "The default follows the game clock")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name, variant = LEVELS[args.course]
    level = args.level or ROOT / "levels" / f"{name}.json"
    rows = load(args.trace, args.limit)
    if args.course == "center":
        from center_course import CenterCourse
        goal = CenterCourse()
        for i, row in enumerate(rows):
            if goal.update(row):
                rows = rows[:i+1]
                break
    preroll = mechanism_phase(rows[0]) if args.preroll is None else args.preroll
    records = run(args.probe, level, variant, samples(rows), preroll, args.stride)
    table = summary(rows, records)
    show(f"{args.course}: {len(records)} starts, median/p90 position error in metres", table)
    if args.output:
        args.output.write_text(json.dumps(dict(course=args.course, level=level.name, preroll=preroll, starts=len(records),
                                               summary=table, records=records)))


if __name__ == "__main__":
    main()
