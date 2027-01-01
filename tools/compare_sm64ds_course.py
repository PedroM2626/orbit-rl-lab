"""Compare the simulator with a running Super Mario 64 DS over whole stretches of Tick Tock Clock.

Needs py-desmume and your own USA Rev 1 ROM to record (see `ds_live.py`); recordings stay out of the repository.

  python tools/compare_sm64ds_course.py route RUN.jsonl --output DIR
  python tools/compare_sm64ds_course.py random --states DIR --character luigi --seed 2 --output DIR [--part 0/2] [--attacks]
  python tools/compare_sm64ds_course.py compare --level LEVEL.json FILE.json.gz ... [--json REPORT.json]

`route` plays the buttons of a finished run from the course's entrance, saving a state every 250 controls. `random`
starts from those states, as any of the four characters, and presses buttons at random for four seconds. Every control
(1/30 s) keeps the player's own integers and the state of the mechanisms.

`compare` puts the simulator's player where the game's is and gives it the same buttons. It reports how far apart they
are after 1 to 30 controls, from many starts, and how many single controls end over 0.5, 2 and 10 cm away; after such
a control the simulator is put back on the game's player. The level needs `ds_body` (`import_sm64ds.py --game-body`).
The Thwomp's waits are random in the game, so its recorded state is copied each control. Leave the Amps out of the
level: the game moves them only while the camera sees them.
"""
import argparse
import collections
import gzip
import json
import math
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "python")]
# Beside the fields of `measure_sm64ds_motion.py`: what the states keep to themselves.
HIDDEN = {"ramp": (0x6F0, 2, False), "step": (0x6E3, 1, False), "work": (0x6E5, 1, False), "phase": (0x6E6, 1, False),
          "prev_rise": (0x640, 4, True), "punch": (0x6E2, 1, False)}
# The simulator's order of the states (`ds_motion.rs`), with the unnamed ones as `measure_sm64ds_motion.py` writes them.
PUNCH, TONGUE = "0x2107694", "0x2107154"
STATES = ("Wait", "Walk", "TurnAround", "Crouch", "Crawl", "Jump", "LongJump", "SideFlip", "BackFlip", "Fall", "Land",
          "OnWall", "WallSlide", "WallJump", "Hurt", "BurnFire", "ButtSlide", "StomachSlide", "SlideKickRecover",
          "SlopeJump", "Spin", "0x21076c4", "0x210710c", "0x2107124", "0x21077fc", "0x2107694", "0x210773c", "0x2107754", "0x21076dc",
          TONGUE, "0x210779c", "0x21077b4", "0x21077cc", "0x21077e4", "0x2107334", "0x21073ac", "0x2107814", "0x2107844")
CODES = {name: code for code, name in enumerate(STATES)}
CODES["0x210782c"] = CODES["WallJump"]  # The jump off a pole follows the rules of the wall jump.
CLIMB = "0x21077fc"
WET = ("0x210779c", "0x21077cc", "0x21077e4")
SWIM, FLY, BALLOON = "0x210779c", "0x2107334", "0x21073ac"
# The caps of a recording of `record_sm64ds_special.py`, in the bits after the buttons.
CAPS = {"metal": 8, "fly": 16, "wings": 16, "balloon": 32}
UNKNOWN = -2 ** 31
AFTER = (1, 3, 5, 8, 15, 30)
OFF = 0.005  # metres
UNIT = 409600  # fx32 in a metre
CENTRE = np.array([0, 0.45, 0])  # the simulator's position is this far above the feet


class Recorder:
    def __init__(self):
        import ds_live
        import measure_sm64ds_motion as motion
        motion.FIELDS.update(HIDDEN)
        self.motion, self.keys, self.live = motion, ds_live.KEYS, ds_live.open_live(None)

    def row(self, keys):
        seen = self.live.observe()
        return {"keys": list(keys), "p": self.live.game.player(), "clock": seen["clock"], "dead": seen["dead"],
                "complete": seen["complete"], "mech": self.live.mechanisms()}

    def step(self, keys):
        self.live.game.hold({self.keys.get(key, key) for key in keys})
        for _ in range(2):
            self.live.emulator.skip_next_frame()
            self.live.emulator.cycle()
        return self.row(keys)

    def become(self, character):
        """Write the character in RAM and let the game load it, as `measure_sm64ds_motion.py` does."""
        game, motion = self.live.game, self.motion
        code = motion.CHARACTERS[character]
        for offset, value, size in ((motion.PREVIOUS, game.read(motion.CHARACTER, 1, False), 1), (motion.NEXT, code, 1),
                                    (motion.CHARACTER, code, 1), (motion.CHANGE, 1, 2)):
            game.poke(motion.PLAYER + offset, value, size)
        for count in range(600):
            if not game.read(motion.CHANGE, 2, False):
                self.live.advance((), 30 + count % 2)
                return True
            self.live.advance((), 1)
        return False

    def route(self, run, output):
        lines = [json.loads(line) for line in run.open(encoding="utf8")]
        self.live.load(self.live.game.states["entry"])
        # Its name starts with the controls the run waited before its first.
        self.live.advance((), 2 * int(run.name[1:].split("_")[0]))
        rows = [self.row(())]
        for line in lines[1:]:
            rows.append(self.step(line["keys"]))
            if len(rows) % 250 == 0:
                self.live.save_state(output / f"{run.stem}_{len(rows) - 1}.dst")
        write(output / f"route_{run.stem}.json.gz", [{"state": "route", "who": "mario", "rows": rows}])

    def random(self, states, character, seed, part, output, attacks=False):
        rng, stretches = random.Random(seed), []
        ways = [("w",), ("w", "d"), ("d",), ("s", "d"), ("s",), ("s", "a"), ("a",), ("w", "a")]
        order = sorted(states.glob("d*_*.dst"), key=lambda path: (path.stem.split("_")[0], int(path.stem.split("_")[-1])))
        for state in order[part[0]::part[1]]:
            self.live.load(state)
            if character == "mario":
                self.live.advance((), 30)
            elif not self.become(character):
                continue
            rows, way, run, jump, crouch, attack = [self.row(())], rng.choice(ways), True, 0, 0, 0
            for _ in range(120):
                if rng.random() < 0.12:
                    way = rng.choice(ways + [()])
                if rng.random() < 0.05:
                    run = not run or rng.random() < 0.6
                jump = jump - 1 if jump else rng.choice([1, 2, 4, 8, 14, 20]) if rng.random() < 0.10 else 0
                crouch = crouch - 1 if crouch else rng.choice([1, 2, 6, 15]) if rng.random() < 0.03 else 0
                if attacks:
                    # A dive needs a running player without the jump button, a slide kick one who crouches.
                    fast = rows[-1]["p"]["speed"] > 0x1C000 and not jump or crouch > 0
                    attack = attack - 1 if attack else rng.choice([1, 2, 5]) if rng.random() < (0.3 if fast else 0.08) else 0
                rows.append(self.step(way + ("run",) * run + ("jump",) * bool(jump) + ("crouch",) * bool(crouch)
                                      + ("attack",) * bool(attack)))
                if rows[-1]["dead"] or rows[-1]["complete"]:
                    break
            stretches.append({"state": state.stem, "who": character, "rows": rows})
        name = "attacks" if attacks else "random"
        write(output / f"{name}_{character}_{seed}_{part[0]}.json.gz", stretches)


def write(path, stretches):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        json.dump(stretches, stream)


def read(path):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    return data if "rows" in data[0] else [{"state": "route", "who": "mario", "rows": data}]


def action(row, before=None):
    """The buttons as an action of a `ds_pad` level: the stick is the heading the game made of the pad."""
    state = (before or row)["p"]["state"]
    keys, result = row["keys"], np.zeros(5, np.float32)
    pad = np.array([("d" in keys) - ("a" in keys), ("w" in keys) - ("s" in keys)], float)
    if pad.any():
        length = 1.0 if "run" in keys else 0.5
        if state in (CLIMB, SWIM, FLY):  # There the pad itself counts.
            result[:2] = pad / np.linalg.norm(pad) * length
        else:
            turn = row["p"]["stick"] / 65536 * math.tau
            result[:2] = math.sin(turn) * length, math.cos(turn) * length
    result[2], result[3], result[4] = "jump" in keys, "crouch" in keys, "attack" in keys
    return result


def player(row, caps=0):
    """What `mrl_follow_ds` takes, in its order."""
    p, keys = row["p"], row["keys"]
    ground = p["ground"] if abs(p["ground"]) < 2 ** 30 else UNKNOWN
    seen = "ramp" in p
    return [p["x"], p["y"], p["z"], p["face"], p["heading"], p["speed"], p["rise"], p["gravity"], p["terminal"],
            CODES[p["state"]], p["timer"], p["stage"], p["combo"], p["crouch_timer"], p["walk_timer"], p["flags"],
            p["collision"], p["floor_class"], p["normal_x"], p["normal_y"], p["normal_z"], ground, p["wall_x"], 0,
            p["wall_z"], ("jump" in keys) | 2 * ("crouch" in keys) | 4 * ("attack" in keys) | caps,
            p["pitch"] if p["state"] in (SWIM, FLY) else p.get("ramp", 0),
            p.get("punch" if p["state"] == PUNCH else "step", 0),
            p["yaw_rate"] if p["state"] in (SWIM, FLY, BALLOON) else p.get("work", 0),
            p["pitch_rate"] if p["state"] in (SWIM, FLY) else p.get("phase", 0), p["peak"] if seen else UNKNOWN, p.get("prev_rise", 0), p["animation"]]


class Follower:
    """A simulator whose mechanisms keep the game's clock and whose player can be put on the game's."""

    def __init__(self, level, variant, character, kind=None):
        from mario_rl import BatchEnv
        self.env, self.clock = BatchEnv(level, variant=variant, num_envs=1, seed=0), 0
        self.caps = CAPS.get(kind, 0)
        self.env.reset(seed=0)
        self.env.set_characters([character])
        self.env.reset(seed=0)

    def start(self, row):
        while self.clock < row["clock"]:
            self.step(np.zeros(5, np.float32))
        self.follow(row)

    def follow(self, row):
        self.env.follow_ds(player(row, self.caps))

    def thwomp(self, row):
        for actor in row["mech"]:
            if actor["kind"] == "thwomp":
                self.env.set_ds_thwomp(actor["y"] - actor["ground"], actor["speed"], actor["state"], actor["timer"],
                                       actor["hold"])

    def step(self, buttons):
        self.env.step(buttons[None])
        self.clock += 1

    def away(self, row):
        feet = np.array(self.env.state(0)["position"]) - CENTRE
        return float(np.linalg.norm(feet - np.array([row["p"][axis] for axis in "xyz"]) / UNIT))


def endless(level, folder, water=None):
    """A copy of the level whose episodes last as long as any recording, with water up to that many units if asked."""
    data = json.loads(level.read_text(encoding="utf8"))
    data["max_steps"] = 1_000_000
    if water is not None:
        side, height = 500.0, water / 100
        data["water"] = [{"id": "water", "depth": 1000.0, "triangles": [[0, 2, 1], [0, 3, 2]],
                          "vertices": [[x, height, z] for x, z in ((-side, -side), (side, -side), (side, side), (-side, side))]}]
    copy = Path(folder) / (level.name if water is None else f"{water}_{level.name}")
    copy.write_text(json.dumps(data), encoding="utf8")
    return copy


def compare(level, variant, path, every):
    """[distances after AFTER, ...] and [(distance, character, stretch, control, state before, state after), ...]."""
    windows, singles = [], []
    for stretch in read(path):
        rows = stretch["rows"]
        broken = (i for i in range(1, len(rows)) if rows[i]["clock"] != rows[i - 1]["clock"] + 1)
        rows = rows[:next(broken, len(rows))]
        if stretch.get("water") is not None:
            # The game enters water by its surface's collision, which the clock it was written into does not have.
            deep = (stretch["water"] - 100) * 4096
            enters = (i for i, row in enumerate(rows) if row["p"]["state"] not in WET and row["p"]["y"] <= deep and row["p"]["rise"] <= 0)
            rows = rows[:next(enters, len(rows))]
        known = [row["p"]["state"] in CODES for row in rows]
        if len(rows) < 2 or not known[0]:
            continue
        course = level if stretch.get("water") is None else endless(level, level.parent, stretch["water"])
        follower, buttons = Follower(course, variant, stretch["who"], stretch.get("kind")), [action(row, before) for before, row in zip(rows[:1] + rows, rows)]
        follower.start(rows[0])
        for i in range(len(rows) - 1):
            if i % every == 0 and i + AFTER[-1] < len(rows) and all(known[i:i + AFTER[-1] + 1]):
                kept, clock, apart = follower.env.snapshot(0), follower.clock, []
                for ahead in range(1, AFTER[-1] + 1):
                    follower.thwomp(rows[i + ahead - 1])
                    follower.step(buttons[i + ahead])
                    if ahead in AFTER:
                        apart.append(follower.away(rows[i + ahead]))
                follower.env.restore(kept)
                kept.close()
                follower.clock = clock
                windows.append(apart)
            follower.thwomp(rows[i])
            follower.step(buttons[i + 1])
            away = follower.away(rows[i + 1])
            if known[i] and known[i + 1]:
                singles.append((away, stretch["who"], stretch["state"], i + 1, rows[i]["p"]["state"],
                                rows[i + 1]["p"]["state"]))
            if known[i + 1] and (away > OFF or not known[i]):
                follower.follow(rows[i + 1])
        follower.env.close()
    return windows, singles


def report(windows, singles):
    table = np.array(windows)
    over = {f"over_{limit:g}_cm": int(sum(single[0] * 100 > limit for single in singles)) for limit in (0.5, 2, 10)}
    return {"starts": len(table), "after_controls": AFTER,
            "median_m": np.median(table, 0).round(5).tolist() if len(table) else [],
            "p90_m": np.percentile(table, 90, axis=0).round(4).tolist() if len(table) else [],
            "mean_m": table.mean(0).round(4).tolist() if len(table) else [],
            "single_controls": len(singles), **over}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("route")
    command.add_argument("run", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("random")
    command.add_argument("--states", type=Path, required=True)
    command.add_argument("--character", choices=("mario", "luigi", "wario", "yoshi"), default="mario")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--part", default="0/1", help="I/N: only every Nth state, from the Ith")
    command.add_argument("--attacks", action="store_true", help="press the attack button too")
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("compare")
    command.add_argument("files", type=Path, nargs="+")
    command.add_argument("--level", type=Path, required=True)
    command.add_argument("--variant", default="star_4_fast")
    command.add_argument("--every", type=int, default=6, help="controls between the starts of the long comparisons")
    command.add_argument("--worst", type=int, default=0, help="list this many of the worst single controls")
    command.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.command != "compare":
        args.output.mkdir(parents=True, exist_ok=True)
        recorder = Recorder()
        if args.command == "route":
            recorder.route(args.run, args.output)
        else:
            part = tuple(int(number) for number in args.part.split("/"))
            recorder.random(args.states, args.character, args.seed, part, args.output, args.attacks)
        return
    results = {}
    folder = tempfile.TemporaryDirectory()
    level = endless(args.level, folder.name)
    for path in args.files:
        name = path.name.removesuffix(".json.gz")
        windows, singles = compare(level, args.variant, path, args.every)
        results[name] = report(windows, singles)
        print(name, json.dumps(results[name]))
        changes = collections.Counter((single[4], single[5]) for single in singles if single[0] > OFF)
        if args.worst:
            print("  ", dict((" -> ".join(names), count) for names, count in changes.most_common(8)))
            for single in sorted(singles, reverse=True)[:args.worst]:
                print("  ", round(single[0], 4), *single[1:])
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
