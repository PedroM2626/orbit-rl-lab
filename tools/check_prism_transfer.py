"""Measure short Twisty windows grouped by observed motion near a rotating prism.

These are kinematic filters. The emulator traces do not identify the face
that caused a contact. Each window starts one control before the event.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fit_transfer_physics import prepare, replace
from route_physics import run


def prisms(level):
    for mesh in level["meshes"]:
        motion = mesh.get("motion", {})
        if mesh["id"].startswith("rotateprism") and motion.get("kind") == "rotate":
            axis = np.array(motion["axis"])
            points = np.array(mesh["vertices"])
            axial = points @ axis
            radial = points - np.outer(axial, axis)
            yield (np.array(mesh["position"]), axis, np.abs(axial).max(),
                   np.linalg.norm(radial, axis=1).max())


def events(data, cylinders):
    for i in range(1, len(data) - 5):
        prev, row, after = data[i - 1:i + 2]
        if any(a["skip"] or max(a["action"][2:]) for a in data[i - 1:i + 5]):
            continue
        for origin, axis, length, radius in cylinders:
            delta = row["feet"] - origin
            along = delta @ axis
            radial = np.linalg.norm(delta - along * axis)
            if abs(along) <= length + .75 and .55 * radius <= radial <= radius + .9:
                break
        else:
            continue
        v = np.asarray(row["velocity"])
        before = np.asarray(prev["velocity"])
        if prev["grounded"] and not row["grounded"] and not after["grounded"] and v[1] < 2:
            yield i - 1, "lost_support"
        if prev["grounded"] and row["grounded"] and v[1] < -2 and after["grounded"]:
            yield i - 1, "descending_on_support"
        if math.hypot(*before[::2]) - math.hypot(*v[::2]) > 3 and not prev["grounded"]:
            yield i - 1, "abrupt_horizontal_stop"


def check(probe, level, traces, profile=None):
    config = json.loads(level.read_text())
    cylinders = list(prisms(config))
    if not cylinders:
        raise ValueError("Expected rotating prism meshes")
    prepared = []
    for trace in traces:
        data, _, phase = prepare(trace, "twisty")
        prepared.append((data, phase, list(events(data, cylinders))))
    report = {}
    with TemporaryDirectory() as tmp:
        cases = {"baseline": {}, "no_coast": {"galaxy_air.coast": 0, "galaxy_air.ledge": 0.}}
        if profile:
            fitted = json.loads(profile.read_text())
            if fitted["course"] != "twisty":
                raise ValueError("Expected a Twisty calibration")
            cases["fitted"] = fitted["changes"]
        for name, changes in cases.items():
            path = Path(tmp) / "prisms.json"
            path.write_text(json.dumps(replace(config, changes)))
            groups = defaultdict(list)
            for data, phase, windows in prepared:
                if not windows:
                    continue
                records = run(probe, path, "spinning_spinning", data,
                              phase + changes.get("phase", 0), 1, (1, 5))
                index = {r["index"]: r["errors"] for r in records}
                for i, label in windows:
                    if i not in index or len(index[i]) != 2:
                        raise ValueError(f"Missing window {i}")
                    start, end = index[i]
                    groups[label].append([math.hypot(*end["position"]), end["position"][1],
                                          float(start["grounded"] != data[i+1]["grounded"]),
                                          math.hypot(*start["velocity"][::2])])
            report[name] = {}
            for label, values in groups.items():
                distance, height, mismatch, speed = np.mean(values, axis=0)
                report[name][label] = dict(windows=len(values), position_5_m=distance,
                                           height_bias_5_m=height, contact_error_1=mismatch,
                                           horizontal_velocity_error_1_mps=speed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("level", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--profile", type=Path, help="Fitted report.json to compare")
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
