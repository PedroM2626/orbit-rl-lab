"""Measures the camera of recorded Super Mario Galaxy runs for `mario_rl.galaxy_camera`.

    python tools/galaxy_camera.py OUTPUT RECORDING:STAGE:X,Y,Z [...]

RECORDING is a trace of tools/dolphin_telemetry.py, STAGE the name of its stage archive and X,Y,Z what turns the game's
places (metres) into the level's. Direction comes from the recording; distance, lens and height of the watched point from
the stage camera that looks the same way. The output holds measurements of the game: keep it under local_assets or runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent)]
from calibrate_motion import parse_bcsv, rarc_files

STAGES = Path(__file__).parents[1] / "local_assets/smg1/StageData/DATA/files/StageData"
USUAL = (15.0, 45.0, 1.5)  # distance, field of view and lift where no stage camera looks the recorded way


def stage_cameras(stage):
    files = rarc_files(next(STAGES.rglob(stage + ".arc")).read_bytes())
    data = next(v for k, v in files.items() if k.lower().endswith(".bcam"))
    rows = parse_bcsv(data, ["camtype", "id", "dist", "angleB", "angleA", "fovy", "woffset.Y"])
    out = []
    for r in rows:
        if r["camtype"] == "CAM_TYPE_XZ_PARA" and r["id"][:2] in ("c:", "g:", "o:") and r["dist"]:
            a, b = -(r["angleA"] or 0), r["angleB"] or 0
            back = [np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)]
            out.append((np.array(back), (r["dist"] / 100, r["fovy"], (r["woffset.Y"] or 0) / 100)))
    return out


def section(recording, stage, offset):
    cameras, points = stage_cameras(stage), []
    with open(recording, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if "camera" not in row or row.get("stage") != stage:
                continue
            place = np.array(row["position"]) / 100 + offset
            view, body = np.array(row["camera"], float), -np.array(row["gravity"], float)
            if points and np.linalg.norm(place - points[-1][0]) < 0.4 and view[2] @ points[-1][1] > 0.9986:
                continue
            seen, lens = max(((back @ view[2], lens) for back, lens in cameras), default=(0, USUAL))
            points.append((place, view[2], view[1], body, lens if seen > np.cos(0.12) else USUAL))
    place, back, up, body, lens = (np.array(v).round(4) for v in zip(*points))
    box = [place.min(0).tolist(), place.max(0).tolist()]
    return {"stage": stage, "box": box, "place": place.tolist(), "back": back.tolist(), "up": up.tolist(), "body": body.tolist(),
                "lens": lens.tolist()}


def main():
    sections = []
    for text in sys.argv[2:]:
        recording, stage, offset = text.rsplit(":", 2)
        sections.append(section(recording, stage, np.array([float(v) for v in offset.split(",")])))
        lens = np.array(sections[-1]["lens"])
        known = np.mean(np.any(lens != USUAL, axis=1))
        print(f"{stage}: {len(lens)} places, {known:.0%} with a stage camera that looks the same way")
    Path(sys.argv[1]).write_text(json.dumps({"sections": sections}), encoding="utf-8")


if __name__ == "__main__":
    main()
