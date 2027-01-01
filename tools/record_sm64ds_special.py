"""Record the real Super Mario 64 DS swimming, flying with the wings, floating as a balloon and as metal Mario in the water.

None of the recorded stages has water or caps, so the game is made to do each: its water height, its caps' flags and the
player's state are written into RAM, after which the game's own code moves him with random buttons. Same format as
`compare_sm64ds_course.py random`, whose `compare` reads the result with a level that has water at the height printed.

  python tools/record_sm64ds_special.py --states DIR --kind swim --character mario --seed 0 --output DIR
"""
import argparse
from pathlib import Path
import random

from compare_sm64ds_course import HIDDEN, Recorder, write
from ds_live import KEYS
from measure_sm64ds_motion import FIELDS, PLAYER

WATER = 0x02098990  # gWaterHeight
FALL = 0x21072D4
SWIM, METAL_GROUND, METAL_WATER, FLY, BALLOON = 0x210779C, 0x21077CC, 0x21077E4, 0x2107334, 0x21073AC
# daPly_c: name -> offset, bytes
PARTS = {"state": (0x370, 4), "pitch": (0x92, 2), "pace": (0x640, 4), "yaw_rate": (0x69C, 2), "pitch_rate": (0x69E, 2),
         "timer": (0x6A4, 2), "powerup": (0x6AE, 2), "balloon_timer": (0x6C0, 2), "step": (0x6E3, 1), "work": (0x6E5, 1),
         "metal": (0x6F9, 1), "balloon": (0x6FD, 1), "wings": (0x6FF, 1), "under_water": (0x706, 1),
         "airborne": (0x6DE, 1), "stage": (0x6E1, 1), "combo": (0x6A8, 2),
         "collision": (0x6E9, 1), "air_state": (0x712, 1)}


def start(recorder, kind, rng, args=None):
    """Puts the running game into `kind`; returns the height of its water in units, if there is any."""
    game = recorder.live.game
    poke = lambda name, value: game.poke(PLAYER + PARTS[name][0], value, PARTS[name][1])
    field = lambda name, value: game.poke(PLAYER + FIELDS[name][0], value, FIELDS[name][1])
    y = game.read(*FIELDS["y"])
    surface = None
    if kind in ("swim", "metal"):
        surface = y // 4096 + rng.choice([90, 150, 260, 900])
        game.poke(WATER, surface * 4096, 4)
        poke("under_water", 1)
    if kind == "swim":
        field("y", y + 30 * 4096)
        for name, value in (("speed", 0), ("rise", 0), ("gravity", 0), ("terminal", -0xC000)):
            field(name, value)
        for name, value in (("pitch", 0), ("pace", 0), ("yaw_rate", 0), ("pitch_rate", 0), ("step", 1), ("work", 0),
                            ("timer", 0), ("state", SWIM)):
            poke(name, value)
    elif kind == "metal":
        poke("metal", 1)
        poke("powerup", 600)
        field("gravity", -0x1800)
        field("terminal", -0x14000)
        poke("state", METAL_GROUND)
    elif kind == "fly":
        poke("wings", 1)
        poke("powerup", 1800)
        field("y", y + 400 * 4096)
        poke("airborne", 1)
        poke("collision", 0)
        poke("air_state", 1)
        for name, value in (("speed", 0x20000), ("rise", 0x8000), ("gravity", 0), ("terminal", -0x4B000)):
            field(name, value)
        for name, value in (("pitch", 0), ("pace", 0), ("yaw_rate", 0), ("pitch_rate", 0), ("step", 1), ("state", FLY)):
            poke(name, value)
    elif kind == "wings":  # His next jump is the third of the combo.
        poke("wings", 1)
        poke("powerup", 1800)
        poke("stage", 1)
        poke("combo", 8)
    elif kind == "balloon":
        field("y", y + 200 * 4096)
        for name, value in (("speed", 0), ("rise", 0x8000), ("gravity", 0), ("terminal", -0xC000)):
            field(name, value)
        for name, value in (("airborne", 1), ("collision", 0), ("air_state", 1), ("balloon", 1), ("balloon_timer", 900),
                            ("pace", 0x8000), ("timer", 0), ("state", BALLOON)):
            poke(name, value)
    elif kind == "pole":  # Beside the clock's pole, a little under its top.
        x, top, z = args.pole
        for name, value in (("x", x + 50), ("y", top - 150), ("z", z)):
            field(name, value * 4096)
        for name, value in (("speed", 0), ("rise", 0)):
            field(name, value)
        for name, value in (("airborne", 1), ("collision", 0), ("air_state", 1), ("state", FALL)):
            poke(name, value)
    return surface


def climb(rng):
    """Catches the pole, climbs to its top, pushes up once more for the handstand, turns on his hands and comes off."""
    keys = [()] * 6 + [("w", "run")] * 40 + [()] * rng.choice([1, 4]) + [("w",)] * rng.choice([20, 34, 50])
    for way in rng.sample([("d",), ("a",), ()], 2):
        keys += [way] * rng.choice([6, 15])
    if rng.random() < 0.6:
        return keys + [("jump",)] * 9 + [("w",)] * 12
    return keys + [("s",)] * 45 + [("w",)] * 30


def record(recorder, args):
    FIELDS.update({"pitch": (0x92, 2, True), "pitch_rate": (0x69E, 2, True), "yaw_rate": (0x69C, 2, True)})
    rng, stretches = random.Random(args.seed), []
    ways = [("w",), ("w", "d"), ("d",), ("s", "d"), ("s",), ("s", "a"), ("a",), ("w", "a"), ()]
    states = sorted(args.states.glob("d2_*.dst"), key=lambda path: int(path.stem.split("_")[-1]))
    index, count = (int(number) for number in args.part.split("/"))
    for state in states[index::count]:
        recorder.live.load(state)
        if args.character == "mario":
            recorder.live.advance((), 30)
        elif not recorder.become(args.character):
            continue
        surface = start(recorder, args.kind, rng, args)
        rows, way, run, jump, crouch = [recorder.row(())], rng.choice(ways), False, 4 * (args.kind == "wings"), 0
        for keys in climb(rng) if args.kind == "pole" else ():
            rows.append(recorder.step(keys))
        for _ in range(0 if args.kind == "pole" else args.controls):
            if rng.random() < 0.08:
                way = rng.choice(ways)
            if rng.random() < 0.04:
                run = not run
            jump = jump - 1 if jump else rng.choice([1, 3, 8, 14, 30]) if rng.random() < 0.12 else 0
            crouch = crouch - 1 if crouch else rng.choice([1, 4]) if rng.random() < 0.006 else 0
            attack = args.kind != "fly" and rng.random() < 0.02
            rows.append(recorder.step(way + ("run",) * run + ("jump",) * bool(jump) + ("crouch",) * bool(crouch)
                                      + ("attack",) * attack))
            if rows[-1]["dead"] or rows[-1]["complete"]:
                break
        stretches.append({"state": state.stem, "who": args.character, "kind": args.kind, "water": surface, "rows": rows})
    write(args.output / f"{args.kind}_{args.character}_{args.seed}_{index}.json.gz", stretches)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--kind", choices=("swim", "metal", "fly", "wings", "balloon", "pole"), required=True)
    parser.add_argument("--character", choices=("mario", "luigi", "wario", "yoshi"), default="mario")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pole", type=int, nargs=3, metavar=("X", "TOP", "Z"), help="of `--kind pole`, in units")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--controls", type=int, default=150)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    record(Recorder(), args)


if __name__ == "__main__":
    main()
