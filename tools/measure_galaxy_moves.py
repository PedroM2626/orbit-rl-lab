"""Play short button sequences as Mario or Luigi in Dolphin, and the same ones in the simulator.

Every sequence starts from the entry state of the course, and the simulator runs it from its own
start without any correction. `record` needs the smg-rl environment and the local discs; `compare`
needs only the recording and a level with the game's own movement (`player_physics.galaxy_walk`).
Recordings come from the game: keep them out of the repository.

  python tools/measure_galaxy_moves.py record twisty OUT.json --character luigi
  python tools/measure_galaxy_moves.py compare OUT.json LEVEL.json --variant spinning_spinning
"""
import argparse
import json
from pathlib import Path
import random
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WAIT = 20  # controls without input first: both courses ignore the stick for some frames


def details():
    """Stick directions square to the way he faces in the air, and how he walks off after a pound and a crouch."""
    jump, crouch, named = ["jump"], ["crouch"], {}
    for ahead, sides in (("w", "ad"), ("s", "ad"), ("a", "ws"), ("d", "ws")):
        for side in sides:
            named[f"square_{ahead}{side}"] = [[14, [ahead]], [8, [ahead] + jump], [18, [side]], [10, [ahead]]]
    pound = [[8, jump], [1, crouch]]
    for way in ("w", "s", "d", "a", "wd"):
        named[f"pound_{way}"] = pound + [[45, list(way)]]
    named["pound_late"] = pound + [[24, []], [20, ["w"]]]
    named["pound_turn"] = pound + [[18, ["a"]], [24, ["w"]]]
    named["pound_held"] = [[8, jump], [14, ["w", "crouch"]], [25, ["w"]]]
    named["pound_jump"] = pound + [[11, []], [20, jump]]
    for length in (4, 12, 16, 20):
        named[f"crouch_{length}"] = [[14, ["w"]], [length, ["w"] + crouch], [20, []]]
    named["crouch_on"] = [[14, ["w"]], [20, ["w"] + crouch], [20, ["w"]]]
    named["crouch_walk"] = [[4, crouch], [30, ["w"] + crouch], [16, []]]
    for length in (1, 3, 6, 10):
        named[f"stand_up_{length}"] = [[length, crouch], [24, ["w"]]]
    named["stand_up_late"] = [[8, crouch], [3, []], [24, ["w"]]]
    leap = [[14, ["w"]], [6, ["w"] + jump], [1, ["w"] + crouch]]
    for name, keys in (("on", ["w"]), ("side", ["d"]), ("none", [])):
        named[f"pound_run_{name}"] = leap + [[40, keys]]
    named["pound_run_late"] = leap + [[24, []], [20, ["w"]]]
    named["pound_hop"] = [[2, ["w"]], [6, ["w"] + jump], [1, crouch], [40, ["w"]]]
    for wait in (9, 10, 12, 13, 14, 16):
        named[f"pound_jump_{wait}"] = pound + [[wait, []], [3, jump], [12, []]]
    return named


def sequences(count=40, seed=7):
    """Named lists of [controls, keys]: the basic moves, then random mixtures."""
    w, jump = ["w"], ["jump"]
    run = [14, w]
    named = {
        "run": [[20, w], [20, []]],
        "run_short": [[6, w], [20, []]],
        "turn_side": [run, [16, ["d"]], [10, []]],
        "turn_back": [run, [20, ["s"]], [10, []]],
        "stand_tap": [[1, jump], [35, []]],
        "stand_hold": [[30, jump], [15, []]],
        "run_tap": [run, [1, w + jump], [30, w]],
        "run_hold": [run, [20, w + jump], [15, w]],
        "triple": [run, [10, w + jump], [9, w], [10, w + jump], [13, w], [12, w + jump], [30, w]],
        "air_back": [run, [8, w + jump], [22, ["s"]], [10, []]],
        "air_side": [run, [8, w + jump], [22, ["d"]], [10, []]],
        "long_jump": [run, [1, w + ["crouch"]], [1, w + ["crouch", "jump"]], [40, w]],
        "backflip": [[6, ["crouch"]], [1, ["crouch", "jump"]], [45, []]],
        "side_flip": [run, [2, ["s"]], [1, ["s", "jump"]], [35, ["s"]]],
        "spin": [[1, ["spin"]], [30, []]],
        "run_spin": [run, [1, w + ["spin"]], [25, w]],
        "jump_spin": [run, [8, w + jump], [1, w + ["spin"]], [30, w]],
        "pound": [[8, jump], [1, ["crouch"]], [35, []]],
        "crouch_run": [run, [20, w + ["crouch"]], [10, []]],
    }
    rng = random.Random(seed)
    while len(named) < count:
        phases, total = [], 0
        while total < 60:
            length = rng.randint(1, 14)
            keys = list(rng.choice([["w"], ["w"], ["s"], ["a"], ["d"], ["w", "a"], ["w", "d"], []]))
            keys += [k for k, p in (("jump", .35), ("crouch", .12), ("spin", .12)) if rng.random() < p]
            phases.append([length, keys])
            total += length
        named[f"mix_{len(named):02}"] = phases
    return named


def body(emulator, actor, size=0x730):
    """The first bytes of the game's `Mario`, which the actor points to and which points back to it."""
    read = emulator.memory.reader.read_bytes
    for pointer in struct.unpack(">256I", read(actor, 1024)):
        if 0x80000000 <= pointer < 0x94000000 and pointer % 4 == 0 and struct.pack(">I", actor) in read(pointer, 16):
            return read(pointer, size)
    return b""


def record(args):
    sys.path[:0] = [str(ROOT / "tools")]
    from dolphin_robustness import open_dolphin
    from dolphin_telemetry import observe
    from tempfile import TemporaryDirectory
    out = {}
    with TemporaryDirectory() as folder:
        emulator, slot, _ = open_dolphin(args.course, Path(folder), args.index)
        try:
            for name, phases in (details() if args.details else sequences(args.count, args.seed)).items():
                if args.only and not name.startswith(tuple(args.only)):
                    continue
                emulator.load_slot(slot)
                if args.character != "mario":
                    from dolphin_character import Character
                    Character(emulator).use(args.character, observe(emulator)["actor"])
                rows = []
                for keys in [[]] * WAIT + [keys for length, keys in phases for _ in range(length)]:
                    emulator.advance(tuple(keys))
                    state = observe(emulator)
                    rows.append(dict(keys=keys, **{k: state[k] for k in ("position", "camera", "grounded")}))
                    if args.details:
                        rows[-1]["mario"] = body(emulator, state["actor"]).hex()
                    if state["dead"]:
                        break
                out[name] = rows
        finally:
            emulator.close()
    args.output.write_text(json.dumps(dict(course=args.course, character=args.character, sequences=out)))


def control(row):
    keys, (right, _, back) = set(row["keys"]), np.array(row["camera"])
    stick = (("d" in keys) - ("a" in keys)) * right[[0, 2]]
    ahead = -back[[0, 2]] / max(np.linalg.norm(back[[0, 2]]), 1e-6)
    stick = stick + (("w" in keys) - ("s" in keys)) * ahead
    length = np.linalg.norm(stick)
    stick = stick / length if length > 1e-6 else np.zeros(2)
    return np.array([[*stick, "jump" in keys, "crouch" in keys, "spin" in keys]], np.float32)


def compare(args):
    sys.path[:0] = [str(ROOT / "python")]
    from tempfile import TemporaryDirectory
    from mario_rl import BatchEnv
    recording = json.loads(args.recording.read_text())
    level = json.loads(args.level.read_text())
    level["character"] = recording["character"]
    if recording["character"] == "luigi":
        level["player_physics"]["galaxy_luigi"] = (
            dict(inertia_slip=.95) if recording["course"] == "twisty" else {})
    # The camera decides how the game reads a slanted stick. Only Galaxy 2 shortens it along a view
    # that looks down; Galaxy 1 takes the heading of the camera (calcMoveDir).
    heading = [1, 0, 1] if recording["course"] != "twisty" else [1, 1, 1]

    def looks(row):
        look = -np.array(row["camera"][2]) * heading
        return list(look / np.linalg.norm(look))

    ends, shift = [], None
    with TemporaryDirectory() as folder:
        path = Path(folder) / args.level.name

        def environment():
            path.write_text(json.dumps(level))
            return BatchEnv(path, variant=args.variant, seed=0)

        for name, rows in recording["sequences"].items():
            if args.only and name not in args.only:
                continue
            game = np.array([r["position"] for r in rows]) / 100
            if shift is None:  # where he stands before the first input
                env = environment()
                env.reset(seed=0)
                for row in rows[:WAIT]:
                    env.step(control(row))
                shift = np.array(env.state(0)["position"]) - game[WAIT - 1]
                env.close()
            level["camera_path"] = [dict(position=list(at + shift), look=looks(row)) for at, row in zip(game, rows)]
            env = environment()
            env.reset(seed=0)
            errors = []
            for i, row in enumerate(rows):
                env.step(control(row))
                state = env.state(0)
                errors.append(np.array(state["position"]) - shift - game[i])
                if args.only:
                    print(i - WAIT, "+".join(row["keys"]), "game", (game[i] - game[WAIT - 1]).round(3),
                          "error", errors[-1].round(3), int(state["grounded"]), int(row["grounded"]))
            env.close()
            lengths = np.linalg.norm(errors, axis=1)[WAIT:]
            first = next((i for i, e in enumerate(lengths) if e > .1), None)
            ends.append(lengths[-1])
            print(f"{name:12} end {lengths[-1]:6.3f} m  largest {lengths.max():6.3f} m  over 10 cm from {first}")
    print(json.dumps(dict(course=recording["course"], character=recording["character"], sequences=len(ends),
                          median_end_m=round(float(np.median(ends)), 4), mean_end_m=round(float(np.mean(ends)), 4),
                          within_5_cm=int(sum(e < .05 for e in ends)), over_30_cm=int(sum(e > .3 for e in ends)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("record")
    r.add_argument("course", choices=("twisty", "sweet-sweet"))
    r.add_argument("output", type=Path)
    r.add_argument("--character", choices=("mario", "luigi"), default="mario")
    r.add_argument("--count", type=int, default=40)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--details", action="store_true", help="The sequences of `details` instead")
    r.add_argument("--only", nargs="+", default=[], help="The sequences whose names start so")
    r.add_argument("--index", type=int, default=0, help="Another number for each emulator open at once")
    c = commands.add_parser("compare")
    c.add_argument("recording", type=Path)
    c.add_argument("level", type=Path)
    c.add_argument("--variant")
    c.add_argument("--only", nargs="+", default=[], help="Print every control of these sequences")
    args = parser.parse_args()
    (record if args.command == "record" else compare)(args)


if __name__ == "__main__":
    main()
