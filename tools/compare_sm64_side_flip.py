"""Compare, press by press, when libsm64 and the simulator turn a press of A into a side flip."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest
from compare_sm64_jumps import ROOT
from compare_sm64_run import (
    MEASURED_GROUND_RESPONSE, MEASURED_JUMP_RESPONSE, compare, flat_pad,
)
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from sm64_responses import without_responses


ACT_SIDE_FLIP = 0x01000887
ACT_FLAG_AIR = 0x800
# A side flip leaves its launch control rising at 18.6 - 36 / 30 m/s.
SIDE_FLIP_RISE = 17.4
PRESS_CONTROLS = 3

# Phase lengths from these approaches fixed the one value the sources do not give,
# the length of the turnaround animation. The other groups were compared afterwards.
WALKING = {
    "measured_speeds": [(f"run{n}", n, {}) for n in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20, 24, 30, 40, 50, 70)],
    "other_speeds": [(f"run{n}", n, {}) for n in (1, 2, 18, 27, 35)],
    "angles": [
        (name, 30, {"back": back}) for name, back in (
            ("180", (-1.0, 0.0)), ("135", (-0.7071, 0.7071)), ("105", (-0.259, 0.966)),
            ("95", (-0.087, 0.996)), ("-135", (-0.7071, -0.7071)), ("weak", (-0.4, 0.0)),
        )
    ],
    "partial_stick": [
        (f"stick{stick}_run{n}", n, {"stick": stick}) for stick in (0.72, 0.86) for n in (12, 30)
    ],
    "released_first": [(f"released{r}", 30, {"release": r}) for r in (1, 2, 3, 4, 6, 9)],
}
# name, jump presses as (control, held), stick during the approach
LANDINGS = {
    "measured_landings": [("short_jump", [(17, 2)], 1.0)],
    "other_landings": [
        ("long_hold", [(32, 14)], 1.0), ("slow_tap", [(10, 1)], 1.0),
        ("after_double", [(17, 12), (42, 8)], 1.0), ("partial_stick", [(26, 6)], 0.86),
    ],
}


def walking_controls(run_controls, press, *, stick=1.0, back=(-1.0, 0.0), release=0):
    controls = np.zeros((run_controls + 45, 5), np.float32)
    controls[:run_controls, 0] = stick
    controls[run_controls + release :, :2] = back
    controls[run_controls + press : run_controls + press + PRESS_CONTROLS, 2] = 1
    # A neutral first control skips the heading check of `compare` for short approaches.
    return np.concatenate([np.zeros((1, 5), np.float32), controls]), run_controls + press + 1


def landing_controls(presses, stick, reverse=None, press=None):
    controls = np.zeros((120, 5), np.float32)
    controls[1:, 0] = stick
    for first, held in presses:
        controls[first : first + held, 2] = 1
    if reverse is not None:
        controls[reverse:, :2] = (-stick, 0)
        controls[press : press + PRESS_CONTROLS, 2] = 1
    return controls


def cases(level, rom, library, reference_library):
    for group, rows in WALKING.items():
        for name, run_controls, options in rows:
            presses = range(options.get("release", 0), 26)
            yield group, name, [(k, *walking_controls(run_controls, k, **options)) for k in presses]
    for group, rows in LANDINGS.items():
        for name, jumps, stick in rows:
            _, original, _ = compare(
                level, rom, library, landing_controls(jumps, stick), reference_library=reference_library
            )
            landing = next(
                i for i in range(jumps[-1][0] + 2, len(original))
                if not original[i]["reference_action"] & ACT_FLAG_AIR
            )
            for delay in (-3, 0, 1, 3, 5, 7, 10):
                rows_for_delay = [
                    (k, landing_controls(jumps, stick, landing + delay, landing + delay + k), landing + delay + k)
                    for k in range(14) if landing + delay + k > landing
                ]
                yield group, f"{name}_reverse{delay:+d}", rows_for_delay


def level_document(jump_response, turnaround_motion=False, touchdown_stop=False, landing_recovery=False,
                   walking=False):
    imported = json.loads((ROOT / "levels/tick_tock_clock_original.json").read_bytes())
    document = flat_pad()
    document["player_physics"] = {**without_responses(imported["player_physics"]),
                                  "ground_response": MEASURED_GROUND_RESPONSE}
    document["gravity"] = imported["gravity"]
    if jump_response:
        document["player_physics"]["jump_response"] = MEASURED_JUMP_RESPONSE
    if turnaround_motion:
        document["player_physics"]["n64_turnaround_motion"] = True
    if touchdown_stop:
        document["player_physics"]["n64_touchdown_stop"] = True
    if landing_recovery:
        document["player_physics"]["n64_landing_recovery"] = True
    if walking:
        document["player_physics"]["n64_walking"] = True
    return document


def flips_in_simulator(env, controls, press, settle):
    env.reset()
    for _ in range(settle):
        env.step(np.zeros((1, 5), np.float32))
    for action in controls[: press + 1]:
        env.step(action[None, :])
    return abs(env.state()["velocity"][1] - SIDE_FLIP_RISE) < 1e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--without-jump-response", action="store_true", help="Measure the previous trigger")
    parser.add_argument(
        "--turnaround-motion", action="store_true",
        help="Also move through the turnaround with the source heading and speed",
    )
    parser.add_argument(
        "--touchdown-stop", action="store_true",
        help="Also end a landing control at the substep that lands",
    )
    parser.add_argument(
        "--landing-recovery", action="store_true",
        help="Also follow the source's landing actions; needs --turnaround-motion",
    )
    parser.add_argument(
        "--walking", action="store_true", help="Also walk as the source does; needs --landing-recovery"
    )
    parser.add_argument(
        "--recheck", type=Path, help="Repeat only the simulator side of a report, without the ROM"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    if args.walking and not args.landing_recovery:
        parser.error("--walking requires --landing-recovery")
    if args.landing_recovery and not args.turnaround_motion:
        parser.error("--landing-recovery requires --turnaround-motion")
    if (args.turnaround_motion or args.touchdown_stop) and args.without_jump_response:
        parser.error("--turnaround-motion and --touchdown-stop require the jump response")
    library = _find_library(args.native_library)
    previous = json.loads(args.recheck.read_bytes()) if args.recheck else None
    jump_response = previous["jump_response"] if previous else not args.without_jump_response
    turnaround_motion = (
        previous.get("turnaround_motion", False) if previous else args.turnaround_motion
    )
    touchdown_stop = previous.get("touchdown_stop", False) if previous else args.touchdown_stop
    landing_recovery = previous.get("landing_recovery", False) if previous else args.landing_recovery
    walking = previous.get("walking", False) if previous else args.walking
    document = level_document(jump_response, turnaround_motion, touchdown_stop, landing_recovery, walking)
    with TemporaryDirectory(prefix="mario-rl-side-flip-") as temporary:
        level = Path(temporary) / "level.json"
        level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf8")
        if previous:
            report = {"native_sha256": digest(library), "presses": 0, "differences": []}
            with BatchEnv(level, variant="static", library=library) as env:
                for row in previous["rows"]:
                    for case in row["cases"]:
                        controls = np.asarray(case["controls"], np.float32)
                        found = flips_in_simulator(env, controls, case["press_control"], 120)
                        report["presses"] += 1
                        if found != case["simulator_side_flip"]:
                            report["differences"].append([row["approach"], case["press_after"]])
        else:
            report = {
                "native_sha256": digest(library), "jump_response": jump_response,
                "turnaround_motion": turnaround_motion, "touchdown_stop": touchdown_stop,
                "landing_recovery": landing_recovery, "walking": walking,
                "level_sha256": digest(level), "rows": [],
            }
            for group, approach, presses in cases(level, args.rom, library, args.reference_library):
                row = {"group": group, "approach": approach, "cases": []}
                for after, controls, press in presses:
                    controls = controls[: press + 1]
                    native, original, reference_id = compare(
                        level, args.rom, library, controls, reference_library=args.reference_library
                    )
                    report.update(reference_id)
                    row["cases"].append({
                        "press_after": after, "press_control": press, "controls": controls.tolist(),
                        "reference_action": original[press]["reference_action"],
                        "reference_side_flip": original[press]["reference_action"] == ACT_SIDE_FLIP
                        and original[press - 1]["reference_action"] != ACT_SIDE_FLIP,
                        "simulator_side_flip": abs(native[press]["velocity_mps"][1] - SIDE_FLIP_RISE) < 1e-3,
                    })
                report["rows"].append(row)
                print(approach, sum(c["reference_side_flip"] == c["simulator_side_flip"] for c in row["cases"]),
                      "/", len(row["cases"]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, allow_nan=False)
        output.write("\n")
    if previous:
        print(report["presses"], "presses,", len(report["differences"]), "differences")
    else:
        flat = [c for row in report["rows"] for c in row["cases"]]
        print("agree", sum(c["reference_side_flip"] == c["simulator_side_flip"] for c in flat), "of", len(flat))


if __name__ == "__main__":
    main()
