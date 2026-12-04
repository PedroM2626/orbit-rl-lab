"""Records the Tick Tock Clock mechanisms of Super Mario 64 DS (USA) in the DeSmuME emulator, in the order the game
updates them, with the level's random generator, under each of the four clock settings.

    python tools/measure_sm64ds_clock.py --rom ROM --state STATE --output ds_clock.zip

`STATE` is a savestate of Mario idle at the entrance of Tick Tock Clock. The setting is written into the game's memory
before recording, so the mechanisms start from wherever the savestate left them. Needs the `desmume` Python package,
which this repository does not install. `compare` holds a recording against `ds_clock_oracle`.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import ds_clock_oracle as oracle

# The clock setting and the level's random generator, in RAM.
SETTING, RNG = 0x020988FC, 0x02097C90
# One of the gears, from which the actor list is walked.
GEAR = 0x021771EC
CLOCKS = ("slow", "fast", "random", "stopped")
CONTROLS = {"slow": 600, "fast": 600, "random": 1800, "stopped": 150}
# By actor number: 111 and 112 are the two belts. The Thwomp draws from the same generator.
KINDS = {108: "cube", 110: "pendulum", 111: "belt", 112: "belt", 113: "plunger", 114: "gear", 118: "elevator",
         119: "hand", 120: "platform", 161: "thwomp"}
# What each class keeps of its movement: (name, offset, bytes, signed).
FIELDS = {
    "cube": (("state", 0x376, 1, False), ("timer", 0x374, 2, False), ("speed", 0xA8, 4, True),
             ("offset", 0x370, 4, True), ("angle", 0x90, 2, True), ("target", 0x378, 2, True)),
    "pendulum": (("direction", 0x31E, 2, True), ("accel", 0x320, 2, True), ("angle", 0x322, 2, True),
                 ("speed", 0x324, 2, True), ("pause", 0x328, 2, False)),
    "belt": (("speed", 0x38C, 4, True), ("target", 0x390, 4, True), ("timer", 0x39C, 2, False)),
    "plunger": (("state", 0x336, 1, False), ("timer", 0x334, 2, False), ("speed", 0x98, 4, True),
                ("travel", 0x32C, 4, True), ("previous", 0x330, 4, True)),
    "gear": (("speed", 0x96, 2, True), ("target", 0x92, 2, True), ("yaw", 0x94, 2, True)),
    "elevator": (("y", 0x60, 4, True), ("low", 0x320, 4, True), ("high", 0x324, 4, True),
                 ("direction", 0x328, 1, True), ("timer", 0x32A, 2, False), ("length", 0x32C, 2, False),
                 ("rate", 0xA8, 4, True)),
    "hand": (("timer", 0x31E, 2, False), ("turn_timer", 0x320, 2, False), ("target", 0x322, 2, True),
             ("turn", 0x324, 2, True), ("angle", 0x8E, 2, True)),
    "platform": (("direction", 0x31E, 1, True), ("timer", 0x320, 2, False), ("frames", 0x322, 2, False),
                 ("pitch", 0x8C, 2, True), ("step", 0x92, 2, True)),
    "thwomp": (("y", 0x60, 4, True), ("speed", 0xA8, 4, True), ("state", 0x398, 4, False),
               ("timer", 0x39E, 1, False), ("hold", 0x3A0, 2, False), ("texture", 0x32C, 4, True),
               ("ground", 0x394, 4, True), ("rise", 0x390, 4, True)),
}
# The actor's pose where it follows from a state it keeps, appended to its row.
POSES = {"pendulum": (("roll", 0x90, 2, True),), "gear": (("facing", 0x8E, 2, True),),
         "plunger": (("x", 0x5C, 4, True), ("z", 0x64, 4, True), ("heading", 0x8E, 2, True))}
# The ROM's table values by setting (slow, fast, random, stopped).
WAITS = {"cube": (120, 40, 0, 0), "plunger": (55, 30, 55, 0), "hand": (20, 5, 5, 0)}
SPEEDS = {"pendulum": (13, 22, 13, 0), "elevator": (0x6000, 0xA000, 0x6000, 0), "gear": (200, 400, 0, 0),
          "platform": (200, 600, 200, 0)}


def open_game(rom, state, folder):
    """The emulator, of which a process holds only one, and the copy of the savestate it loads."""
    from desmume.emulator import DeSmuME

    emulator = DeSmuME()
    emulator.open(str(shutil.copy(rom, folder / "game.nds")))
    emulator.volume_set(0)
    return emulator, str(shutil.copy(state, folder / "clock.dst"))


def record(emulator, saved):

    def read(address, size, signed):
        return int.from_bytes(bytes(emulator.memory.unsigned[address:address + size]), "little", signed=signed)

    settings = {}
    for setting, clock in enumerate(CLOCKS):
        emulator.savestate.load_file(saved)
        for _ in range(30):
            emulator.cycle()
        node = GEAR + 0x28
        while read(node, 4, False):
            node = read(node, 4, False)
        actors = []
        while node:
            actor = read(node + 8, 4, False)
            number = read(actor + 0xC, 2, False)
            if number in KINDS:
                actors.append((number, actor))
            node = read(node + 4, 4, False)
        emulator.memory.write(SETTING, SETTING, 1, [setting])
        emulator.cycle()
        emulator.cycle()

        def rows():
            return [[read(at + offset, size, signed)
                     for _, offset, size, signed in FIELDS[KINDS[number]] + POSES.get(KINDS[number], ())]
                    for number, at in actors]

        last = rows()
        report = {"actors": [KINDS[number] for number, _ in actors], "start": last, "rng": read(RNG, 4, False),
                  "frames": []}
        # Every frame, as the game's update of 30 Hz does not end on a fixed one.
        for _ in range(2 * CONTROLS[clock]):
            emulator.cycle()
            now = rows()
            report["frames"].append([read(RNG, 4, False),
                                     {str(i): row for i, row in enumerate(now) if row != last[i]}])
            last = now
        if read(SETTING, 1, False) != setting:
            raise RuntimeError("the clock setting did not hold")
        settings[clock] = report
    return settings


def machine(kind, clock, values):
    """The oracle's actor in the state a sample shows."""
    setting = CLOCKS.index(clock)
    if kind == "thwomp":
        actor = oracle.Thwomp(values["rise"] - values["ground"])
        actor.height, actor.speed = values["y"] - values["ground"], values["speed"]
        actor.state_, actor.timer = values["state"], [values["timer"]]
        actor.hold, actor.texture = values["hold"], values["texture"]
    elif kind == "cube":
        actor = oracle.Cube(clock, 0x4000, WAITS[kind][setting])
        actor.state_, actor.timer, actor.speed = values["state"], [values["timer"]], values["speed"]
        actor.offset, actor.angle, actor.target = values["offset"], [values["angle"]], values["target"]
    elif kind == "pendulum":
        actor = oracle.Pendulum(clock, SPEEDS[kind][setting])
        actor.direction, actor.accel = values["direction"], values["accel"]
        actor.angle, actor.speed, actor.pause = values["angle"], values["speed"], [values["pause"]]
    elif kind == "belt":
        actor = oracle.Belt(clock)
        actor.speed, actor.target, actor.timer = [values["speed"]], [values["target"]], [values["timer"]]
    elif kind == "plunger":
        actor = oracle.Plunger(clock, WAITS[kind][setting])
        actor.state_, actor.timer, actor.speed = values["state"], [values["timer"]], values["speed"]
        actor.travel, actor.previous = values["travel"], values["previous"]
    elif kind == "gear":
        actor = oracle.Gear(clock, SPEEDS[kind][setting])
        actor.speed, actor.target, actor.yaw = [values["speed"]], [values["target"]], values["yaw"]
    elif kind == "elevator":
        actor = oracle.Elevator(clock, SPEEDS[kind][setting], values["high"] - values["low"])
        actor.direction, actor.height = values["direction"], values["y"] - values["low"]
        actor.timer, actor.length = [values["timer"]], values["length"]
    elif kind == "hand":
        actor = oracle.Hand(clock, -1092, WAITS[kind][setting])
        actor.angle, actor.target = [values["angle"]], values["target"]
        actor.step_timer, actor.direction_timer = [values["timer"]], [values["turn_timer"]]
        actor.turn_step = values["turn"]
    else:
        actor = oracle.Platform(clock, SPEEDS[kind][setting])
        actor.direction, actor.timer = values["direction"], [values["timer"]]
        actor.frames, actor.pitch = values["frames"], values["pitch"]
    return actor


def shown(kind, actor, values):
    """What a sample of `actor` would show; `values` gives what no method changes."""
    if kind == "thwomp":
        return {"y": actor.height + values["ground"], "speed": actor.speed, "state": actor.state_,
                "timer": actor.timer[0], "hold": actor.hold, "texture": actor.texture, "ground": values["ground"],
                "rise": values["rise"]}
    if kind == "cube":
        return {"state": actor.state_, "timer": actor.timer[0], "speed": actor.speed, "offset": actor.offset,
                "angle": actor.angle[0], "target": actor.target}
    if kind == "pendulum":
        return {"direction": actor.direction, "accel": actor.accel, "angle": actor.angle, "speed": actor.speed,
                "pause": actor.pause[0]}
    if kind == "belt":
        return {"speed": actor.speed[0], "target": actor.target[0], "timer": actor.timer[0]}
    if kind == "plunger":
        return {"state": actor.state_, "timer": actor.timer[0], "speed": actor.speed, "travel": actor.travel,
                "previous": actor.previous}
    if kind == "gear":
        return {"speed": actor.speed[0], "target": actor.target[0], "yaw": actor.yaw}
    if kind == "elevator":
        return {"y": actor.height + values["low"], "low": values["low"], "high": values["high"],
                "direction": actor.direction, "timer": actor.timer[0], "length": actor.length, "rate": actor.rate}
    if kind == "hand":
        return {"timer": actor.step_timer[0], "turn_timer": actor.direction_timer[0], "target": actor.target,
                "turn": actor.turn_step, "angle": actor.angle[0]}
    return {"direction": actor.direction, "timer": actor.timer[0], "frames": actor.frames, "pitch": actor.pitch,
            "step": actor.step_now}


def sequence(first, last):
    """The generator's states from `first` to `last`."""
    states = [first]
    while states[-1] != last:
        if len(states) > 1000:
            raise ValueError("the generator did not reach the next sample")
        rng = [states[-1]]
        oracle.next_random(rng)
        states.append(rng[0])
    return states


def fits(kind, clock, before, after, states):
    """The places in `states` from which one update of `before` draws and gives `after`: (place, draws)."""
    found = []
    for place, state in enumerate(states):
        actor, rng, draws = machine(kind, clock, before), [state], 0
        actor.step(rng)
        if shown(kind, actor, before) != after:
            continue
        while state != rng[0]:
            probe = [state]
            state, draws = oracle.next_random(probe), draws + 1
        if place + draws < len(states):
            found.append((place, draws))
    return found


def compare(report, clock):
    """Holds every update of every mechanism against the oracle. Returns the updates compared by class, those that no
    update explains, and for the frames where two or more drew: how many drew in the game's list order."""
    names = [[name for name, *_ in FIELDS[kind]] for kind in report["actors"]]
    frames = [(report["rng"], report["start"])]
    for rng, changed in report["frames"]:
        rows = list(frames[-1][1])
        for index, row in changed.items():
            rows[int(index)] = row
        frames.append((rng, rows))
    compared, unexplained, drawn = {}, [], {}
    for index, kind in enumerate(report["actors"]):
        kept = len(names[index])
        changes = [n for n in range(1, len(frames)) if frames[n][1][index][:kept] != frames[n - 1][1][index][:kept]]
        previous, k = 0, 0
        while k < len(changes):
            before = dict(zip(names[index], frames[previous][1][index]))
            # A frame may end inside an update, which then shows in two samples.
            for span in (1, 2, 3):
                if k + span > len(changes):
                    continue
                n = changes[k + span - 1]
                after = dict(zip(names[index], frames[n][1][index]))
                found = fits(kind, clock, before, after, sequence(frames[previous][0], frames[n][0]))
                if found:
                    compared[kind] = compared.get(kind, 0) + 1
                    if span == 1 and all(draws for _, draws in found):
                        states = sequence(frames[previous][0], frames[n][0])
                        drawn.setdefault(n, []).append([states[place] for place, _ in found])
                    k, previous = k + span, n
                    break
            else:
                unexplained.append((changes[k], index, kind))
                previous, k = changes[k], k + 1
    shared = {n: places for n, places in drawn.items() if len(places) > 1}
    ordered = 0
    for n, starts in shared.items():
        states = sequence(frames[n - 1][0], frames[n][0])
        at = 0
        for options in starts:
            later = sorted(place for place, state in enumerate(states) if state in options and place >= at)
            if not later:
                break
            at = later[0] + 1
        else:
            ordered += 1
    return compared, unexplained, (ordered, len(shared))


def poses(report):
    """The samples whose pose is the one the state gives, and all samples, by class: a pendulum's roll is its angle, a
    gear faces its yaw, and a plunger stands, along its heading, at its travel plus the speed of the same update."""
    rows, samples = list(report["start"]), []
    for _, changed in report["frames"]:
        for index, row in changed.items():
            rows[int(index)] = row
        samples.append(list(rows))
    found = {}
    for index, kind in enumerate(report["actors"]):
        if kind not in POSES:
            continue
        names = [name for name, *_ in FIELDS[kind] + POSES[kind]]
        series = [dict(zip(names, sample[index])) for sample in samples]
        if kind == "plunger":
            heading = series[0]["heading"] * math.pi / 32768
            along = [row["x"] * math.sin(heading) + row["z"] * math.cos(heading) - row["travel"] - row["speed"]
                     for row in series]
            home = median(along)
            # The two that face a diagonal add up rounded steps along each axis: within a sixteenth of a unit, which
            # is 0.6 mm.
            good = sum(abs(value - home) <= 256 for value in along)
        else:
            state, pose = ("angle", "roll") if kind == "pendulum" else ("yaw", "facing")
            good = sum(row[state] == row[pose] for row in series)
        matched, total = found.get(kind, (0, 0))
        found[kind] = (matched + good, total + len(series))
    return found


def write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        info = ZipInfo("recordings.json", date_time=(2026, 12, 4, 0, 0, 0))
        archive.writestr(info, json.dumps(report, separators=(",", ":")) + "\n", ZIP_DEFLATED, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="Idle at the entrance of Tick Tock Clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="mario-rl-sm64ds-", ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        emulator, saved = open_game(args.rom, args.state, folder)
        first = record(emulator, saved)
        second = record(emulator, saved)
    write(args.output, {"kind": "sm64ds_clock_from_the_game", "rom_sha256": digest(args.rom),
                        "state_sha256": digest(args.state), "second_run_identical": first == second,
                        "settings": first})
    for clock, report in first.items():
        compared, unexplained, order = compare(report, clock)
        print(clock, compared, "unexplained", len(unexplained), "drawn in list order", order, "poses", poses(report))


if __name__ == "__main__":
    main()
