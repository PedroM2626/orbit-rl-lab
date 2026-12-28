"""Fit bounded Galaxy movement and DS clock settings to emulator windows.

Use one set of traces to fit and a separate set to measure transfer. The
result is a private level copy. This tool never updates an actor or a policy.
"""
import argparse
import copy
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from calibrate_retail_routes import route_phase
from route_physics import load, phases, run, samples


FIELDS = {
    "ground_response.turn.swing.turn_on_long_jump": [True],
    "galaxy_foot.wall_radius": [.25, .35, .45, .5],
    "galaxy_foot.step_down": [.15, .25, .4],
    "galaxy_foot.cross_slope_drift": [.35, .5, .8, 1.0],
    "galaxy_air.fall_entry": [.10, .20, .25],
    "phase": [-3, -2, -1, 1, 2, 3],
    "galaxy_air.coast": [3, 5, 7],
    "galaxy_air.ledge": [.30, .40, .50],
    "galaxy_air.spin_wall": [.35, .50, .60],
    "ground_response.drive": [21., 23.],
    "ground_response.drag": [2.5, 2.7],
    "ground_response.undriven_drag": [2.7, 3.1],
    "ground_response.turn.swing.rate": [.14, .16],
    "ground_response.turn.swing.frames": [12, 14, 16, 18],
    "long_jump_speed": [9.4, 9.6],
    "long_jump_forward": [9.8, 10.2],
}
HORIZONS = (1, 5, 15, 30)
COURSES = {
    "twisty": ("SecretAthleticGalaxy", "spinning_spinning"),
    "sweet-sweet": ("BeltConveyerExGalaxy", "scenario_1"),
    "center": ("KoopaBattleVs3Galaxy", "course_before_bowser"),
    "ttc": ("ttc", "star_4_fast"),
}


def replace(base, changes):
    doc = copy.deepcopy(base)
    for key, value in changes.items():
        if key == "phase":
            continue
        if key == "hand_controls":
            hands = [mesh for mesh in doc["meshes"]
                     if mesh["id"] == "ds_ttc_mech_ct_mecha10_a0_t0_038_fast"]
            if len(hands) != 1:
                raise ValueError("Expected exactly one fast upper hand")
            hands[0]["rotation"][1] = value * math.tau / 600
            continue
        parent = doc["player_physics"]
        *parts, leaf = key.split(".")
        for part in parts:
            parent = parent[part]
        parent[leaf] = value
    return doc


def metrics(errors):
    arr = np.array(errors)
    return {str(h): dict(n=len(arr), mean=float(np.mean(x)), p90=float(np.percentile(x, 90)))
            for h, x in zip(HORIZONS, arr.T)}


def score(table):
    # Normalize errors by horizon so long falls don't dominate short turns.
    return sum((v["mean"] + .25 * v["p90"]) / int(h) for h, v in table["all"].items())


def improves(report):
    # Reject a phase or physics change that improves only the fitting runs.
    before, after = report["before"], report["after"]
    return bool(report["changes"]) and score(after) < score(before) and all(
        after["all"]["30"][key] <= before["all"]["30"][key] for key in ("mean", "p90"))


def export_profile(report_path, level, output):
    report = json.loads(report_path.read_text())
    if not improves(report):
        raise ValueError("No validated improvement. Keep the original level")
    name = report["course"].replace("-", "_") + "_retail.json"
    if level.name != name:
        raise ValueError("Wrong level for this profile")
    if report.get("level_sha256") != hashlib.sha256(level.read_bytes()).hexdigest():
        raise ValueError("Base level changed since calibration")
    candidate = replace(json.loads(level.read_text()), report["changes"])
    output.mkdir(parents=True, exist_ok=False)
    (output / name).write_text(json.dumps(candidate))
    (output / "report.json").write_text(json.dumps(report, indent=2))


def prepare(path, course):
    rows = load(path)
    if len(rows) <= max(HORIZONS):
        raise ValueError(f"Short trace {path}")
    if rows[0]["stage"] != COURSES[course][0]:
        raise ValueError(f"Unexpected stage in {path}")
    if course == "ttc":
        # A dialogue pauses the DS mechanisms. Keep the last pose of a
        # frozen interval so the next delivered pad still follows that pose.
        phase = rows[0]["clock"]
        rows = [a for a, b in zip(rows, rows[1:]) if a["clock"] != b["clock"]] + rows[-1:]
        if len(rows) <= max(HORIZONS):
            raise ValueError(f"Too few active DS controls in {path}")
        data = samples(rows)
        for sample, following in zip(data, rows[1:]):
            sample["ds_run"] = "run" in following["keys"]
        return data, phases(rows), phase
    return samples(rows), phases(rows), route_phase(course, rows[0])


def evaluate(probe, level, variant, traces, offset, pool):
    def one(trace):
        data, names, phase = trace
        rec = run(probe, level, variant, data, phase + offset, 3, HORIZONS)
        return [(names[item["index"]], [math.hypot(*e["position"]) for e in item["errors"]])
                for item in rec]
    groups = {"all": []}
    for rows in pool.map(one, traces):
        for label, errors in rows:
            groups["all"].append(errors)
            groups.setdefault(label, []).append(errors)
    if not groups["all"]:
        raise ValueError("No comparable windows")
    return {k: metrics(v) for k, v in groups.items()}


def fit(args):
    def fingerprints(files):
        return {hashlib.sha256(p.read_bytes()).digest() for p in files}
    if fingerprints(args.fit) & fingerprints(args.check):
        raise ValueError("Use separate fitting and evaluation traces")
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.level.read_text())
    variant = COURSES[args.course][1]
    train, test = [[prepare(p, args.course) for p in files] for files in [args.fit, args.check]]
    path = args.output / args.level.name
    with ThreadPoolExecutor(args.workers) as pool:
        def measure(changes, traces):
            path.write_text(json.dumps(replace(base, changes)))
            return evaluate(args.probe, path, variant, traces, changes.get("phase", 0), pool)
        best = {}
        initial = measure(best, train)
        loss = score(initial)
        fields = FIELDS
        if args.course == "ttc":
            fields = ({"phase": FIELDS["phase"]} if args.ds_clock == "phase"
                      else {"hand_controls": [117., 123., 126.4]})
        for key, values in fields.items():
            for value in values:
                trial = dict(best, **{key: value})
                cost = score(measure(trial, train))
                if cost < loss * .998:
                    best, loss = trial, cost
            print(args.course, key, loss, best, flush=True)
        report = dict(course=args.course, changes=best, fit_score=[score(initial), loss],
                      fit=[p.as_posix() for p in args.fit], check=[p.as_posix() for p in args.check],
                      before=measure({}, test), after=measure(best, test))
    report["level_sha256"] = hashlib.sha256(args.level.read_bytes()).hexdigest()
    report["accepted"] = improves(report)
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print("evaluation", score(report["before"]), score(report["after"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("course", choices=COURSES)
    for name in ("probe", "level", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", nargs="+", type=Path, required=True)
    p.add_argument("--check", nargs="+", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--ds-clock", choices=("phase", "hand"), default="phase")
    fit(p.parse_args())
