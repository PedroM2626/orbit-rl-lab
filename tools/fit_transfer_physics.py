"""Fit bounded Galaxy contact and steering parameters to short emulator windows.

Use one set of traces to fit and a separate set to measure transfer. The
result is a private level copy. This tool never updates an actor or a policy.
"""
import argparse
import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from calibrate_retail_routes import route_phase
from route_physics import load, phases, run, samples


FIELDS = {
    "phase": [-3, -2, -1, 1, 2, 3],
    "galaxy_air.coast": [3, 5, 7],
    "galaxy_air.ledge": [.30, .40, .50],
    "galaxy_air.spin_wall": [.35, .50, .60],
    "ground_response.drive": [21., 23.],
    "ground_response.drag": [2.5, 2.7],
    "ground_response.undriven_drag": [2.7, 3.1],
    "ground_response.turn.swing.rate": [.14, .16],
    "long_jump_speed": [9.4, 9.6],
    "long_jump_forward": [9.8, 10.2],
}
HORIZONS = (1, 5, 15, 30)


def replace(base, changes):
    doc = copy.deepcopy(base)
    for key, value in changes.items():
        if key == "phase":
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


def prepare(path, course):
    rows = load(path)
    if len(rows) <= max(HORIZONS):
        raise ValueError(f"Short trace {path}")
    stage = {"twisty": "SecretAthleticGalaxy", "sweet-sweet": "BeltConveyerExGalaxy"}[course]
    if rows[0]["stage"] != stage:
        raise ValueError(f"Unexpected stage in {path}")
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
    if set(map(Path.resolve, args.fit)) & set(map(Path.resolve, args.check)):
        raise ValueError("Use separate fitting and evaluation traces")
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.level.read_text())
    variant = "scenario_1" if args.course == "sweet-sweet" else "spinning_spinning"
    train, test = [[prepare(p, args.course) for p in files] for files in [args.fit, args.check]]
    path = args.output / args.level.name
    with ThreadPoolExecutor(args.workers) as pool:
        def measure(changes, traces):
            path.write_text(json.dumps(replace(base, changes)))
            return evaluate(args.probe, path, variant, traces, changes.get("phase", 0), pool)
        best = {}
        initial = measure(best, train)
        loss = score(initial)
        for key, values in FIELDS.items():
            for value in values:
                trial = dict(best, **{key: value})
                cost = score(measure(trial, train))
                if cost < loss * .998:
                    best, loss = trial, cost
            print(args.course, key, loss, best, flush=True)
        report = dict(course=args.course, changes=best, fit_score=[score(initial), loss],
                      fit=[p.as_posix() for p in args.fit], check=[p.as_posix() for p in args.check],
                      before=measure({}, test), after=measure(best, test))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print("evaluation", score(report["before"]), score(report["after"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("course", choices=["twisty", "sweet-sweet"])
    for name in ("probe", "level", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", nargs="+", type=Path, required=True)
    p.add_argument("--check", nargs="+", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    fit(p.parse_args())
