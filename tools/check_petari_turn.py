"""Check the way a Galaxy run turns, from the Petari decompilation, against frame traces.

Petari (src/Game/Player/MarioMove.cpp, Mario::mainMove) turns the front of a running Mario to the
stick once per frame:

    counter <- counter + 1 while he turns (15 at most), or - 1
    step     = 0.15 rad (0.9 up to a walk speed of 0.1) * sqrt(counter / 15)
    front   <- the direction of the stick if it is closer than 0.1 rad, else `step` nearer to it

The counter starts again when the turn changes side. A turn of more than 2.5 rad with a full
counter goes on at 0.12 rad per frame. A stick exactly behind him turns him pi / 8 to his left and
starts the counter again. Letting go of the stick at speed holds the front for ten
frames. The trace must come from tools/dolphin_frame_trace.py. Prints one JSON summary.
"""
import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np

from check_petari_walk import fields

COUNT = 15


def vector(raw, offset):
    return np.array(struct.unpack_from(">3f", raw, offset), float)


def state(raw, game):
    b = raw.tobytes()
    word = 8 if game == "RMGE01" else 12
    bits = struct.unpack_from(">I", b, word)[0]
    walk = fields(raw, game)
    return dict(front=vector(b, 0x208), wish=vector(b, 0x238), side=vector(b, 0x3D8), stick=vector(b, 0x1C0),
                head=vector(b, 0x1F0), slip=struct.unpack_from(">H", b, 0x3D2)[0],
                stop=struct.unpack_from(">H", b, 0x3D0)[0], count=struct.unpack_from(">H", b, 0x3D4)[0],
                air=bool(bits >> 31), ground=bool(bits >> 30 & 1), turning=bool(bits >> 28 & 1),
                brake=bool(bits >> 27 & 1), walk=float(walk["walk"]), index=int(walk["index"]))


def angle(a, b):
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return math.acos(max(-1.0, min(1.0, float(a @ b) / n))) if n else 0.0


def predict(prev, wish, stick_moved):
    """Front and counter of the next frame, for the stick direction `wish` of that frame."""
    front, up = prev["front"], prev["head"]
    turning = prev["turning"] or stick_moved
    side = np.cross(front, wish)
    count = prev["count"]
    rate = 0.15 if prev["walk"] > 0.1 else 0.9
    if prev["walk"] > 0.1 and prev["index"] < 5:
        rate = 0.04
    if turning:
        if side @ prev["side"] < 0:
            if front @ wish >= 0:
                count = 0
        elif count < COUNT:
            count += 1
        if count < COUNT and prev["index"] > 4:
            rate *= math.sqrt(count / COUNT)
    else:
        count = max(count - 1, 0)
        if count == 0:
            rate *= 0.01
    gap = angle(front, wish)
    if gap < 0.1:
        return wish, count
    if math.pi - gap < 1e-3:  # straight behind him: no side to turn to, 22.5 degrees to his left
        return front * math.cos(math.pi / 8) + np.cross(up, front) * math.sin(math.pi / 8), 0
    share = min(1.0, rate / gap)
    return (front * math.sin(gap * (1 - share)) + wish * math.sin(gap * share)) / math.sin(gap), count


def check(directory):
    raw = np.load(directory / "mario_bytes.npz")["raw"]
    game = json.loads((directory / "summary.json").read_text())["game"]
    states = [state(r, game) for r in raw]
    errors, counts, worst = [], 0, []
    for i in range(1, len(states)):
        a, b = states[i - 1], states[i]
        runs = a["ground"] and b["ground"] and not a["air"] and not b["air"] and a["walk"] > 0.05
        if not runs or a["slip"] or b["slip"] or b["stop"] or b["brake"] or a["brake"] or b["stick"][2] == 0:
            continue
        front, count = predict(a, b["wish"], angle(a["stick"][:2], b["stick"][:2]) > 1e-3)
        # The front stays square to the way his head points, which leans on a slope.
        front = front - b["head"] * (front @ b["head"])
        error = angle(front, b["front"])
        errors.append(error)
        counts += count == b["count"]
        worst.append((round(error, 4), i, round(angle(a["front"], b["front"]), 4), a["count"], b["count"], count,
                      round(angle(a["front"], b["wish"]), 3), round(a["walk"], 2), a["index"], a["turning"]))
    worst.sort(reverse=True)
    return dict(trace=directory.name, game=game, frames=len(errors),
                within_1e3=int(np.sum(np.array(errors) < 1e-3)) if errors else 0,
                counter=counts, worst=[repr(w) for w in worst[:6]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([check(path) for path in args.traces], indent=1))


if __name__ == "__main__":
    main()
