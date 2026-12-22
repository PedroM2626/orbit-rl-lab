"""Check the decompiled air control against frame-by-frame Dolphin traces.

Mario::doAirWalk (Petari src/Game/Player/MarioJump.cpp; SB4E01 0x8039E770 in Ghidra) changes
the horizontal part of mJumpVec on every airborne frame. With `m` the stick as a horizontal
vector of length up to 1, `f` its part along Mario's front and `t` the frames since takeoff:

- f >= 0: once t is over 15 (30 in a long jump) the speed keeps 0.98 (0.99) of itself. After a
  jump off a floor that carried him the count is 180 for as long as that floor's object is the
  last one seen below him, whether or not anything is below him now.
- f < 0: the part of `m` along the front is scaled by 3 (60 - n) / 60, n being the frames spent
  pulling back, and `m` is cut at 10.
- while `m` points against the motion the speed loses a tenth times the cosine between them.
- the speed gains 39 / (t + 300) m, or 65 / 300 m in a spin jump, which is cut at 6; other
  flights are cut at 32.
- from the apex on, the frame's displacement also gets 1.95 m (13 x 0.15), which is not kept.

39, 65 and 1.95 are 3, 5 and 0.15 times the walk speed of 13; Luigi's is 15.

Galaxy 1 flattens the camera axes on the ground. Galaxy 2 does not, so that forward and back on
the stick lose the camera's pitch: `m` is shorter by max(|cos|, |sin|) of it along that axis.

    python tools/check_petari_air.py runs/frames/sw-a runs/frames/tw-a
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

import check_petari_jump as jump

TOLERANCE = 1e-3  # units per frame; the camera is rebuilt from telemetry
STICK, FRONT, VELOCITY, BACK_FRAMES = 0x1C0, 0x208, 0x160, 0x3CA
WALK_SPEED = {"mario": 13.0, "luigi": 15.0}  # mWalkSpeed
# Offsets that differ: flags with the carried-jump bit, sensor of the floor he jumped from, stun.
LAYOUT = {"RMGE01": (0x10, 0x8D8, 0x428), "SB4E01": (0x14, 0x8DC, 0x424)}


def level(v, gravity):
    return v - (v @ gravity) * gravity


def unit(v):
    size = np.linalg.norm(v)
    return v / size if size > 1e-9 else v * 0


def stick_vector(stick, camera, gravity, game):
    """The stick as the horizontal vector that doAirWalk uses."""
    up = -gravity
    x_axis, y_axis, back = (np.array(row[:3]) for row in camera)
    ahead = -back
    if abs(ahead @ up) > abs(y_axis @ up):
        ortho = y_axis * (-1 if ahead @ up > 0 else 1)
    else:
        ortho = ahead * (-1 if y_axis @ up < 0 else 1)
    right = np.cross(ortho, up)
    forward = unit(np.cross(up, x_axis)) if game == "RMGE01" else level(ortho, gravity)
    return unit(right) * stick[0] + forward * stick[1]


def state(raw, game):
    flags_at, from_at, stun_at = LAYOUT[game]
    vector = lambda at: np.array(struct.unpack_from(">3f", raw, at), float)
    return dict(jump.state(raw, game), stick=vector(STICK), front=vector(FRONT), moved=vector(VELOCITY),
                pulls=struct.unpack_from(">H", raw, BACK_FRAMES)[0],
                carried=struct.unpack_from(">I", raw, flags_at)[0] >> (31 - 0x17) & 1,
                left=struct.unpack_from(">I", raw, from_at)[0],
                stun=struct.unpack_from(">H", raw, stun_at)[0])


def predict(prev, now, gravity, m, floor, who="mario"):
    """The next horizontal jump vector and the extra displacement of the frame."""
    kind, frames, walk = now["type"], prev["timer"], WALK_SPEED[who]
    speed, down = level(prev["jump"], gravity), now["jump"] @ gravity
    along = m @ now["front"]
    if kind != 8:
        if along >= -1e-6:  # a stick straight to the side rounds to either sign
            keep, begin = (0.99, 30) if kind == 5 else (0.98, 15)
            if now["carried"] and floor == now["left"]:
                begin = 180
            if frames > begin:
                speed = speed * keep
        else:
            pull = 3 * (60 - now["pulls"]) / 60 if now["pulls"] < 60 else 0.0
            m = m + now["front"] * along * (pull - 1)
            if -(m @ now["front"]) > 10:
                m = unit(m) * 10
        against = unit(m) @ unit(speed + down * gravity)
        if against < 0:
            speed = speed * (1 + 0.1 * against)
    speed = speed + m * walk * (5 / 300 if kind == 8 else 3 / (frames + 300))
    cap = 6.0 if kind == 8 else 32.0
    if np.linalg.norm(speed) > cap:
        speed = unit(speed) * cap
    return speed, m * (0.15 * walk if down >= 0 else 0.0)


def check(directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    summary = json.loads((directory / "summary.json").read_text())
    game, who = summary["game"], summary.get("character", "mario")
    states = [state(r.tobytes(), game) for r in np.load(directory / "mario_bytes.npz")["raw"]]
    errors, leans, misses, kinds, skipped, carried = [], [], [], {}, 0, 0
    for i in range(1, len(rows)):
        prev, now, row = states[i - 1], states[i], rows[i]
        gravity = np.array(row["gravity"], float)
        if jump.predict(prev, now, gravity, who) is None or now["stun"] or now["type"] in (3, 11):
            skipped += not row["grounded"]
            continue
        # The view matrix in memory is written a frame late.
        camera = rows[min(i + 1, len(rows) - 1)]["camera"]
        m = stick_vector(now["stick"], camera, gravity, game)
        want, lean = predict(prev, now, gravity, m, row.get("floor_sensor"), who)
        got = level(now["jump"], gravity)
        error = float(np.linalg.norm(got - want))
        errors.append(error)
        leans.append(float(np.linalg.norm(level(now["moved"] - prev["jump"] - lean, gravity))))
        kinds[now["type"]] = kinds.get(now["type"], 0) + 1
        carried += now["carried"] and prev["timer"] > 15
        if error > TOLERANCE:
            misses.append(dict(frame=row["frame"], type=now["type"], timer=prev["timer"], error=round(error, 4),
                               carried=now["carried"], same_floor=row.get("floor_sensor") == now["left"],
                               got=got.round(3).tolist(), want=want.round(3).tolist()))
    errors, leans = np.array(errors), np.array(leans)
    return dict(trace=str(directory), game=game, character=who, frames=len(rows), checked=int(errors.size),
                skipped_airborne=skipped, jump_types=kinds, late_carried=int(carried),
                exact=int((errors <= TOLERANCE).sum()), displacement_exact=int((leans <= TOLERANCE).sum()),
                max_error=float(errors.max()) if errors.size else 0.0, misses=misses[:40])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([check(t) for t in args.traces], indent=1))


if __name__ == "__main__":
    main()
