"""Replay a recorded Dolphin trace one frame at a time and log Mario's internal state.

Live traces hold one row per decision (two frames). This tool loads the same entry
state, holds each decision's buttons for two single frames and records, after every
frame, the telemetry of dolphin_telemetry.observe plus the raw bytes of the game's
``Mario`` object. For Galaxy 1 (RMGE01) it also decodes the fields named in the Petari
decompilation (include/Game/Player/Mario.hpp at the revision pinned by smg-rl):
movement flags at 0x008, velocity 0x160, front vector 0x208, normalised walk speed
0x278, the slow-start timer 0x404 and the sink timer 0x735. Galaxy 2 keeps the raw
bytes only; its layout differs and is found by comparing those bytes with motion.
Each row also names the hit sensor of the last floor seen below him, which the air
control compares with the one he jumped from, and the counters that turn a shake of the
controller into a spin.

The raw bytes come from the user's own disc and stay under runs/ (ignored by Git).

Run with the smg-rl environment:
    python tools/dolphin_frame_trace.py sweet-sweet runs/x/trace.jsonl runs/frames-x --decisions 120
"""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

MARIO_BYTES = 0xB00
# Mario's last floor below: a Triangle, whose hit sensor names the object it belongs to.
FLOOR_TRIANGLE = {"RMGE01": 0x45C, "SB4E01": 0x458}
TRIANGLE_SENSOR = 0x8
# MarioActor (updateSwingAction and updateControllerSwing): frames until another spin,
# frames the shake detector is ignored for, shake seen by the detector, spin asked for.
SWING_FIELDS = {
    "RMGE01": (("spin_wait", 0x946, ">H"), ("shake_wait", 0xF1C, ">H"),
               ("shaking", 0xF20, ">B"), ("spin_asked", 0xF00, ">B")),
    "SB4E01": (("spin_wait", 0xE3E, ">H"), ("shake_wait", 0x100A, ">H"),
               ("shaking", 0x100E, ">B"), ("spin_asked", 0xFFC, ">B")),
}
# Petari, include/Game/Player/Mario.hpp: (name, offset, struct format).
RMGE01_FIELDS = (
    ("movement_low", 0x008, ">I"),
    ("movement_high", 0x00C, ">I"),
    ("velocity", 0x160, ">3f"),
    ("velocity_after", 0x178, ">3f"),
    ("front", 0x208, ">3f"),
    ("walk_speed", 0x278, ">f"),
    ("jump_vec", 0x2D4, ">3f"),
    ("stop_timer", 0x3D0, ">H"),
    ("slow_start", 0x404, ">H"),
    ("target_walk_index", 0x71C, ">B"),
    ("sink_timer", 0x735, ">B"),
)


def decode(raw, fields):
    out = {}
    for name, offset, fmt in fields:
        values = struct.unpack_from(fmt, raw, offset)
        out["m_" + name] = list(values) if len(values) > 1 else values[0]
    return out


def mario_bytes(memory, actor):
    offset = memory.profile.mario_offset
    pointer = struct.unpack(">I", memory.reader.read_bytes(actor + offset, 4))[0]
    if not 0x80000000 <= pointer < 0x81800000 or pointer % 4:
        raise RuntimeError(f"Mario pointer {pointer:#x} is outside main memory")
    return pointer, memory.reader.read_bytes(pointer, MARIO_BYTES)


def swing(memory, game, actor):
    """The counters that decide whether a shake of the controller becomes a spin."""
    return {name: struct.unpack(fmt, memory.reader.read_bytes(actor + offset, struct.calcsize(fmt)))[0]
            for name, offset, fmt in SWING_FIELDS[game]}


def floor_sensor(memory, game, raw):
    """Pointer to the hit sensor of the last floor seen below Mario (0 without one)."""
    triangle = struct.unpack_from(">I", raw, FLOOR_TRIANGLE[game])[0]
    if not 0x80000000 <= triangle < 0x81800000:
        return 0
    return struct.unpack(">I", memory.reader.read_bytes(triangle + TRIANGLE_SENSOR, 4))[0]


def record(course, source, output, decisions=None, character="mario"):
    from dolphin_robustness import open_dolphin
    from dolphin_telemetry import observe
    from smg_rl.memory import MemoryFault

    rows = [json.loads(line) for line in Path(source).open()]
    if decisions is not None:
        rows = rows[:decisions + 1]
    output.mkdir(parents=True, exist_ok=False)
    emulator, slot, _ = open_dolphin(course, output, 0, frame_skip=1)
    game = emulator.memory.profile.game_id
    fields = RMGE01_FIELDS if game == "RMGE01" else ()
    raws, frames, mismatches, ended = [], [], 0, None
    try:
        emulator.load_slot(slot)
        played = None
        if character != "mario":
            from dolphin_character import Character
            played = Character(emulator)
            number = played.use(character, observe(emulator)["actor"])
        with (output / "frames.jsonl").open("w") as stream:
            for i, row in enumerate(rows):
                for half in (0, 1) if i else (1,):
                    if i:
                        emulator.advance(tuple(row["keys"]))
                    state = observe(emulator)
                    if played and played.current(number) != character:
                        raise RuntimeError("the game changed the character back")
                    pointer, raw = mario_bytes(emulator.memory, state["actor"])
                    entry = dict(decision=i, frame=2 * i - 1 + half if i else 0, keys=row["keys"],
                                 mario=pointer, floor_sensor=floor_sensor(emulator.memory, game, raw),
                                 **swing(emulator.memory, game, state["actor"]),
                                 **state, **decode(raw, fields))
                    print(json.dumps(entry), file=stream)
                    raws.append(np.frombuffer(raw, np.uint8))
                    frames.append(entry["frame"])
                # The source trace was taken every two frames: the second frame must match.
                mismatches += list(state["position"]) != row.get("position")
    except MemoryFault as error:  # the scene closed (death or exit): keep what was recorded
        if not raws:
            raise
        ended = str(error)
    finally:
        emulator.close()
    np.savez_compressed(output / "mario_bytes.npz", frames=np.asarray(frames), raw=np.stack(raws))
    summary = dict(course=course, game=game, character=character, source=str(source), decisions=len(rows) - 1,
                   frames=len(frames), position_mismatches=mismatches, ended=ended,
                   named_fields=["m_" + name for name, *_ in fields])
    (output / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("course", choices=("sweet-sweet", "twisty", "center"))
    parser.add_argument("source", type=Path, help="trace.jsonl with keys and positions")
    parser.add_argument("output", type=Path)
    parser.add_argument("--decisions", type=int, help="Stop after this many decisions")
    parser.add_argument("--character", choices=("mario", "luigi"), default="mario",
                        help="luigi: his constants, written in the temporary emulator (tools/dolphin_character.py); "
                             "the positions of a trace of Mario then no longer match")
    args = parser.parse_args()
    print(json.dumps(record(args.course, args.source, args.output.resolve(), args.decisions, args.character)))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
