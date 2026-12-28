"""Test a contact adjustment against an existing Wii calibration on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fit_transfer_physics import COURSES, evaluate, improves, prepare, replace, score


def compare(probe, level, profile, traces, tangent_speed=False, landing_reach=0.,
            steep_drift_gain=0.):
    previous = json.loads(profile.read_text())
    course = previous["course"]
    if course == "ttc" or hashlib.sha256(level.read_bytes()).hexdigest() != previous["level_sha256"]:
        raise ValueError("Expected the original Wii level for this profile")
    if not previous["accepted"]:
        raise ValueError("Expected a validated starting profile")
    changes = dict(previous["changes"])
    if tangent_speed:
        changes["galaxy_foot.tangent_speed"] = True
    if landing_reach:
        changes["galaxy_foot.landing_reach"] = landing_reach
    if steep_drift_gain:
        changes["galaxy_foot.steep_drift_gain"] = steep_drift_gain
    if changes == previous["changes"]:
        raise ValueError("No change to compare")
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in traces]
    if len(set(hashes)) != len(hashes) or set(hashes) & {r["sha256"] for r in previous["fit"]}:
        raise ValueError("Duplicate trace or overlap with fitting data")
    data = [prepare(p, course) for p in traces]
    base = json.loads(level.read_text())
    report = dict(course=course, level_sha256=previous["level_sha256"],
                  previous_changes=previous["changes"], changes=changes,
                  fit=previous["fit"], check=[dict(trace="/".join(p.parts[-3:]), sha256=h)
                                             for p, h in zip(traces, hashes)])
    with TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
        path = Path(folder) / level.name
        for label, config in (("before", previous["changes"]), ("after", changes)):
            path.write_text(json.dumps(replace(base, config)))
            report[label] = evaluate(probe, path, COURSES[course][1], data,
                                     config.get("phase", 0), pool)
    report["validation_score"] = [score(report[k]) for k in ("before", "after")]
    report["accepted"] = improves(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "level", "profile"):
        parser.add_argument(name, type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--tangent-speed", action="store_true")
    parser.add_argument("--landing-reach", type=float, default=0.)
    parser.add_argument("--steep-drift-gain", type=float, default=0.)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
