"""Collect the Dolphin captures of Mario's moves (tools/dolphin_scenario.py) into one report.

  python tools/galaxy_moves_report.py CAPTURE_DIRECTORY... --output benchmarks/galaxy_moves_dolphin_20261202.json

Each capture keeps its scenario and, per control (two Wii frames), the keys, the height above the start in
centimetres, the horizontal step in centimetres, whether Mario was on the floor, and the Dolphin scene
frame. The figures in tools/galaxy_responses.py were fitted to these.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(path):
    capture = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = capture["samples"]
    rows, previous = [], capture["initial"]["position"] if False else None
    positions = [sample["position_cm"] for sample in samples]
    for index, sample in enumerate(samples):
        before = positions[index - 1] if index else positions[0]
        here = positions[index]
        rows.append([",".join(sample["keys"]), round(here[1], 1),
                     round(math.hypot(here[0] - before[0], here[2] - before[2]), 2),
                     int(sample["grounded"]), sample["frame"]])
    return {"capture": path.stem, "course": capture["course"], "slot": capture["slot"],
            "state_sha256": capture["state_sha256"], "phases": capture["phases"],
            "columns": ["keys", "height_cm", "horizontal_step_cm", "grounded", "scene_frame"], "controls": rows,
            "source_sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    captures = []
    for directory in args.directories:
        for path in sorted(directory.glob("*.json")):
            captures.append(summary(path))
    report = {"kind": "dolphin_captures_of_mario_moves", "scope": (
        "Super Mario Galaxy 1 (Sweet Sweet start) and 2 (Twisty Trials start) in Dolphin through the smg-rl "
        "harness, digital keys, two Wii frames per control. Camera-relative forward is `w`."),
        "captures": captures}
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(len(captures), "captures ->", args.output)


if __name__ == "__main__":
    main()
