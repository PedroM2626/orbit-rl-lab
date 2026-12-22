"""Check the slide on steep floors of Galaxy, from the Petari decompilation, against frame traces.

Petari (src/Game/Player/MarioSlip.cpp, Mario::slopeMove) keeps a velocity of its own for the slide.
On a floor of 44.5 degrees or more, once per frame:

    slide <- slide without its part into the floor; this moves him during the frame
    slide <- slide + 0.01 units per degree of the floor, downhill
    slide <- turned to straight downhill by a twentieth (less under 30 degrees)
    slide <- 0.8 of its speed + 0.2 of 22 (20 with the stick uphill) if it is faster than that

A slide starts with what is left of the last move on the floor. The stick moves him sideways, up to
10 units per frame, a twentieth nearer to that each frame. The trace must come from
tools/dolphin_frame_trace.py. Prints one JSON summary.
"""
import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np

ACCEL, FAST, BRAKED, ASSIST = 0.01, 22.0, 20.0, 0.05


def downhill(normal, up):
    along = normal * normal.dot(up) - up
    size = np.linalg.norm(along)
    return along / size if size > 1e-6 else np.zeros(3)


def nearer(a, b, share):
    """MR::vecBlendSphere: from the direction `a`, `share` of the angle to `b`."""
    angle = math.acos(max(-1.0, min(1.0, float(a.dot(b)))))
    if angle < 1e-4 or math.pi - angle < 1e-4:
        return a
    return (a * math.sin((1 - share) * angle) + b * math.sin(share * angle)) / math.sin(angle)


def slide_frame(slide, normal, up, braked=False):
    """One frame on a steep floor: what moves him, and the slide it leaves."""
    slide = slide - normal * slide.dot(normal)
    degrees = math.degrees(math.acos(max(-1.0, min(1.0, float(normal.dot(up))))))
    down = downhill(normal, up)
    after = slide + down * degrees * ACCEL
    speed = np.linalg.norm(after)
    if speed > 1e-6:
        after = nearer(after / speed, down, min(degrees / 30, 1) * ASSIST) * speed
    top = BRAKED if braked else FAST
    if speed > top:
        after = after * ((0.8 * speed + 0.2 * top) / speed)
    return slide, after


def state(raw, game):
    b = raw.tobytes()
    word, late = (8, 0) if game == "RMGE01" else (12, 4)
    bits = struct.unpack_from(">2I", b, word)
    vector = lambda o: np.array(struct.unpack_from(">3f", b, o), float)  # noqa: E731
    return dict(air=bool(bits[0] >> 31), ground=bool(bits[0] >> 30 & 1), slides=bool(bits[1] >> 28 & 1),
                slide=vector(0x8F8 + late), normal=vector(0x368))


def check(folder):
    game = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["game"]
    raw = np.load(folder / "mario_bytes.npz")["raw"]
    rows = [json.loads(line) for line in (folder / "frames.jsonl").open(encoding="utf-8")]
    s = [state(r, game) for r in raw]
    steep = lambda x: x["ground"] and not x["air"] and x["slides"]  # noqa: E731
    errors, starts = [], []
    for i in range(1, min(len(rows), len(s))):
        a, b = s[i - 1], s[i]
        if not steep(b) or b["normal"].dot(-np.array(rows[i]["gravity"])) > math.cos(math.radians(44.5)):
            continue
        up = -np.array(rows[i]["gravity"], float)
        if steep(a):
            guess = min((np.linalg.norm(slide_frame(a["slide"], b["normal"], up, braked)[1] - b["slide"])
                         for braked in (False, True)))
            errors.append((float(guess), i))
        elif i > 1:
            move = np.array(rows[i - 1]["position"], float) - np.array(rows[i - 2]["position"], float)
            starts.append((float(np.linalg.norm(slide_frame(move, b["normal"], up)[1] - b["slide"])), i))
    return dict(trace=folder.name, game=game, frames=len(errors), within_1e2=sum(e < 1e-2 for e, _ in errors),
                worst=sorted(errors, reverse=True)[:4], starts=starts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    print(json.dumps([check(t) for t in p.parse_args().traces], indent=1))


if __name__ == "__main__":
    main()
