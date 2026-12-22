"""Check the decompiled jump gravity against a frame-by-frame Dolphin trace.

Mario::procJump (Petari src/Game/Player/MarioJump.cpp; the same condition in Ghidra's
decompilation of RMGE01 0x802E46A4) adds to mJumpVec, every airborne frame,

    gravity_vector * mGravityJumping[jump type] * scale

where scale is mGravityRatioA (0.5) while the jump button is still held (_13), for
digital jumps (_E), after the apex (not rising) and for jump type 2, and 1 otherwise.
The component along gravity is then capped at mMaxDropSpeed. The spin jump (type 8)
falls with mSpinJumpGravity (0.25) while its spin flag is 1 and with a quarter of its
gravity after the apex. Galaxy 2 keeps the rule and the constants (Ghidra: SB4E01
0x8039A600 adds gravity times 0x8039A810 times 0x8039AA40), with the jump fields moved
4 bytes and the movement flags 4 bytes later. This tool predicts that
component on each frame from the previous one, using the jump type, flags and jump
vector read from Mario's object (tools/dolphin_frame_trace.py). Luigi has his own gravities.

    python tools/check_petari_jump.py runs/frames/sw-a
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

GRAVITY_JUMPING = (1.8, 1.8, 1.8, 1.8, 1.8, 0.95, 1.8, 2.2, 0.4, 0.9, 1.8, 0.5)
GRAVITY_LUIGI = (1.6, 1.6, 1.6, 1.6, 1.6, 0.9, 1.6, 2.0, 0.35, 0.9, 1.6, 0.4)
GRAVITY_AIR_WALK = 0.1
GRAVITY_RATIO_A = 0.5
MAX_DROP = 35.0  # mMaxDropSpeed[0], normal gravity
SPIN_JUMP_GRAVITY = 0.25
# mGravityJumping and mSpinJumpGravity of each character.
CHARACTERS = {"mario": (GRAVITY_JUMPING, SPIN_JUMP_GRAVITY), "luigi": (GRAVITY_LUIGI, 0.45)}
SPIN_FALL = 0.25
JUMP_VEC, JUMP_TIMER, AIR_WALK = 0x2D4, 0x3BC, 0x3CC
# Offsets that differ: movement flags, jump delay, spin flag, jump type.
LAYOUT = {"RMGE01": (0x8, 0x424, 0x42A, 0x430), "SB4E01": (0xC, 0x420, 0x426, 0x42C)}
TOLERANCE = 1e-4


def flags(raw, at):
    word = struct.unpack_from(">I", raw, at)[0]
    bit = lambda n: (word >> (31 - n)) & 1  # bitfield _N counted from the top bit
    return dict(ground=bit(0x1), digital=bit(0xE), hold=bit(0x13))


def state(raw, game):
    flag_at, delay_at, spin_at, type_at = LAYOUT[game]
    return dict(jump=np.array(struct.unpack_from(">3f", raw, JUMP_VEC)),
                timer=struct.unpack_from(">H", raw, JUMP_TIMER)[0],
                air_walk=struct.unpack_from(">H", raw, AIR_WALK)[0],
                delay=struct.unpack_from(">H", raw, delay_at)[0],
                spin=struct.unpack_from(">H", raw, spin_at)[0],
                type=struct.unpack_from(">I", raw, type_at)[0], **flags(raw, flag_at))


def predict(prev, now, gravity, who="mario"):
    """Next gravity component of the jump vector, or None where the rule does not apply."""
    kind = now["type"]
    if (now["ground"] or prev["ground"] or now["timer"] != prev["timer"] + 1
            or kind >= len(GRAVITY_JUMPING) or (kind == 8 and now["spin"] != 1)
            or now["delay"] or prev["delay"]):
        return None  # take-off, landing, the tornado boost and delayed jumps follow other code
    down = float(prev["jump"] @ gravity)
    rising = down < 0.0
    jumping, spinning = CHARACTERS[who]
    accel = spinning if kind == 8 else jumping[kind]
    if kind == 8 and not rising:
        accel *= SPIN_FALL
    if prev["air_walk"]:
        accel = GRAVITY_AIR_WALK
    scale = GRAVITY_RATIO_A if (now["hold"] or now["digital"] or not rising or kind == 2) else 1.0
    return min(down + accel * scale, MAX_DROP)


def check(directory):
    directory = Path(directory)
    rows = [json.loads(line) for line in (directory / "frames.jsonl").open()]
    raw = np.load(directory / "mario_bytes.npz")["raw"]
    summary = json.loads((directory / "summary.json").read_text())
    game, who = summary["game"], summary.get("character", "mario")
    states = [state(r.tobytes(), game) for r in raw]
    errors, worst, skipped, kinds = [], [], 0, {}
    for i in range(1, len(rows)):
        gravity = np.array(rows[i]["gravity"])
        want = predict(states[i - 1], states[i], gravity, who)
        if want is None:
            skipped += not rows[i]["grounded"]
            continue
        got = float(states[i]["jump"] @ gravity)
        error = abs(got - want)
        errors.append(error)
        kinds[states[i]["type"]] = kinds.get(states[i]["type"], 0) + 1
        if error > TOLERANCE:
            worst.append(dict(frame=rows[i]["frame"], type=states[i]["type"], got=got, want=want))
    errors = np.array(errors)
    return dict(trace=str(directory), game=game, character=who, frames=len(rows), checked=int(errors.size),
                skipped_airborne=skipped, jump_types=kinds,
                exact=int((errors <= TOLERANCE).sum()),
                max_error=float(errors.max()) if errors.size else 0.0, misses=worst[:20])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([check(t) for t in args.traces], indent=1))


if __name__ == "__main__":
    main()
