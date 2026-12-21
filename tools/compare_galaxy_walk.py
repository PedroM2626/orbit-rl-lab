"""Window errors of the Galaxy courses with and without the Petari walk rule.

For each course this takes the accepted calibration report of 21 December 2026
(benchmarks/physics_20261221/contacts/COURSE.json), applies its changes to the private
calibrated level, and measures the same held-out live traces twice: as calibrated, and
with ground_response.galaxy_walk set to the constants of the Petari decompilation.
Prints one JSON report. Traces are looked up under --traces (several roots allowed).
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_transfer_physics import COURSES, evaluate, prepare, replace, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# MarioConst.cpp (mWalkSpeed 13 units per frame = 7.8 m/s, inertias, mSlowStartTime) and the
# speed tables of MarioWalk.cpp. The stick delay was measured on the frame traces.
PETARI_WALK = {
    "top": 7.8, "slow_start_frames": 10, "inertia_stop": .94, "inertia_max": .9,
    "inertia_start": .95, "inertia_release": .85, "inertia_after_jump": .8,
    "inertia_over_speed": .8, "after_jump_frames": 30, "targets": [0, .15, .25, .4, .5, .6, .8, 1.],
    "raise": [.15, .3, .45, .6, .7, .85, .99], "lower": [.02, .2, .4, .5, .65, .75, .98],
    "stick_delay_frames": 3}
LEVELS = {"twisty": "twisty_retail.json", "sweet-sweet": "sweet_sweet_retail.json",
          "center": "center_retail.json"}


def find(trace, roots):
    for root in roots:
        if (root / trace).exists():
            return root / trace
    raise FileNotFoundError(trace)


def with_walk(level):
    level["player_physics"]["ground_response"]["galaxy_walk"] = PETARI_WALK
    return level


def compare(course, probe, roots, output, workers):
    report = json.loads((ROOT / "benchmarks/physics_20261221/contacts" / f"{course}.json").read_text())
    level = ROOT / "local_assets/calibrated_levels" / LEVELS[course]
    if hashlib.sha256(level.read_bytes()).hexdigest() != report["level_sha256"]:
        raise ValueError(f"{level} is not the level of the {course} report")
    base = replace(json.loads(level.read_text()), report["changes"])
    traces = [prepare(find(item["trace"], roots), course) for item in report["check"]]
    variant = COURSES[course][1]
    out = {}
    with ThreadPoolExecutor(workers) as pool:
        for name, doc in (("calibrated", base), ("petari_walk", with_walk(json.loads(json.dumps(base))))):
            path = output / f"{course}_{name}.json"
            path.write_text(json.dumps(doc))
            table = evaluate(probe, path, variant, traces, report["changes"].get("phase", 0), pool)
            out[name] = dict(score=score(table), all=table["all"],
                             phases={k: v for k, v in table.items() if k != "all"})
    return dict(course=course, traces=len(traces), **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("output", type=Path, help="Folder for the private level copies")
    p.add_argument("--courses", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    p.add_argument("--traces", nargs="+", type=Path, default=[ROOT / "runs/retail"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps([compare(c, args.probe, args.traces, args.output, args.workers)
                      for c in args.courses], indent=1))


if __name__ == "__main__":
    main()
