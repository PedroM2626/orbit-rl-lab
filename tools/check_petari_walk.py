"""Check the Galaxy walk-speed rule of the Petari decompilation against frame traces.

Petari (src/Game/Player/MarioWalk.cpp, Mario::updateWalkSpeed and decideWalkAnimation;
MarioMove.cpp, Mario::decideInertia) updates a normalised walk speed once per frame:

    target  = sWalkTargetTable[index] * ramp**2,  ramp = (10 - slow_timer) / 10 while it runs
    inertia = (1 - blend) * ((1 - w) * 0.94 + w * 0.90) + blend * 0.95
    w      <- w * inertia + target * (1 - inertia)

where `blend` is the previous frame's start-spin share (Mario + 0x3F4). The trace must come
from tools/dolphin_frame_trace.py. Frames where another rule applies (no target, air,
turning, over speed) are counted apart. A trace of Luigi is checked with his constants. Prints one JSON summary.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

F = np.float32
# Inertia at rest and at full speed (mInertiaStandardStop and Max) and frames of the start (mSlowStartTime).
CHARACTERS = {"mario": (.94, .9, 10), "luigi": (.99, .92, 20)}
TARGETS = (0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0)


# Galaxy 2 keeps the fields up to 0x404 where Petari names them for Galaxy 1; the bytes of the
# speed index and the sink timer sit eight bytes earlier (found by comparing both traces).
INDEX = {"RMGE01": (0x71C, 0x735), "SB4E01": (0x714, 0x72D)}


def fields(raw, game="RMGE01"):
    b = raw.tobytes()
    index, sink = INDEX[game]
    return dict(walk=F(struct.unpack_from(">f", b, 0x278)[0]), blend=F(struct.unpack_from(">f", b, 0x3F4)[0]),
                slow=struct.unpack_from(">H", b, 0x404)[0], index=raw[index], sink=raw[sink],
                stop=struct.unpack_from(">H", b, 0x3D0)[0], extra=F(struct.unpack_from(">f", b, 0x2D0)[0]))


def predict(prev, now, who="mario"):
    """Walk speed of frame `now` from frame `prev`, or None where the rule does not apply."""
    w = prev["walk"]
    at_rest, at_top, slow = CHARACTERS[who]
    # decideWalkSpeed picks the index after the update, so the frame uses the previous one.
    target = F(TARGETS[prev["index"]]) if prev["index"] < len(TARGETS) else None
    if target is None or target == 0 or w > 1 or prev["sink"] or now["sink"] or prev["stop"] or prev["extra"]:
        return None
    if prev["slow"]:
        ramp = (F(slow) - F(prev["slow"])) / F(slow)
        target = target * ramp * ramp
    base = (F(1) - w) * F(at_rest) + w * F(at_top)
    inertia = (F(1) - prev["blend"]) * base + prev["blend"] * F(.95)
    return w * inertia + target * (F(1) - inertia)


def check(directory):
    frames = [json.loads(line) for line in (directory / "frames.jsonl").open()]
    raw = np.load(directory / "mario_bytes.npz")["raw"]
    summary = json.loads((directory / "summary.json").read_text())
    game, who = summary["game"], summary.get("character", "mario")
    state = [fields(r, game) for r in raw]
    errors, where, skipped = [], [], 0
    for i in range(1, len(state)):
        same = frames[i]["actor_nerve"] == frames[i - 1]["actor_nerve"]
        p = predict(state[i - 1], state[i], who) if frames[i]["grounded"] and frames[i - 1]["grounded"] and same else None
        if p is None:
            skipped += 1
            continue
        errors.append(abs(float(p - state[i]["walk"])))
        where.append(frames[i]["frame"])
    errors = np.asarray(errors)
    return dict(trace=directory.name, game=game, character=who, frames=len(state), checked=int(errors.size), skipped=skipped,
                exact=int((errors == 0).sum()), within_1e6=int((errors <= 1e-6).sum()),
                max_error=float(errors.max()) if errors.size else None,
                worst_frames=[where[i] for i in np.argsort(-errors)[:5] if errors[i] > 0] if errors.size else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path, help="Output folders of dolphin_frame_trace.py")
    args = parser.parse_args()
    print(json.dumps([check(d) for d in args.traces], indent=1))


if __name__ == "__main__":
    main()
