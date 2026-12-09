"""Write a Sweet Sweet level whose six entrance conveyors start in the phase of the canonical Dolphin savestate.

The shipped `sweet_sweet_original.json` starts the entrance rail at the stage's first frame; the canonical savestate
(RMGE01.s01) is 1,323 Wii frames into the scene, so the real conveyors are about 18.8 m further along their wrapped
rail (docs/IMPORT_GALAXY.md#sweet-sweet-entrance-platforms). This applies the same initialisation as
`dolphin_scenario_compare.py --match-sweet-conveyor-phase` to the level itself. No route or action is involved.

  python tools/make_sweet_savestate_level.py --capture runs/sweet_pure_rl/dolphin/conveyors_idle.json
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--level", type=Path, default=ROOT / "levels/sweet_sweet_original.json")
parser.add_argument("--capture", type=Path, required=True, help="dolphin_scenario.py --read-sweet-conveyors output")
parser.add_argument("--output", type=Path, default=ROOT / "levels/sweet_sweet_savestate_phase.json")
args = parser.parse_args()
document = json.loads(args.level.read_text(encoding="utf-8-sig"))
capture = json.loads(args.capture.read_text(encoding="utf-8"))
measured = capture["samples"][0]["sweet_conveyors"]
first_z = {round(r["start_coordinate_cm"]): r["position_cm"][2] * 0.01 for r in measured}
motions = [m["motion"] for m in document["meshes"]
           if m["id"].startswith("holebeltconveyerparts") and m.get("motion", {}).get("path")
           and m["motion"]["path"][0] == [-.3, -1.5, -93.75]]
assert len(motions) == 6 and {round(m["path_phase"] * 100) for m in motions} == set(first_z), "unexpected conveyors"
for motion in motions:
    initial = round(motion["path_phase"] * 100)
    length = math.dist(motion["path"][0], motion["path"][-1])
    motion["path_phase"] = (first_z[initial] - motion["path"][0][2] - motion["path_speed"] / 30) % length
document["id"] = document.get("id", "sweet_sweet") + "_savestate_phase"
document.setdefault("provenance", {})["savestate_conveyor_phase"] = {
    "capture": args.capture.name, "scene_frame": capture["samples"][0].get("frame"),
    "note": "six entrance conveyors initialised to the canonical savestate's measured positions"}
args.output.write_text(json.dumps(document), encoding="utf-8")
print("wrote", args.output, [round(m["path_phase"], 3) for m in motions])
