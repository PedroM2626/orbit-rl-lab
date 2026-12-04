"""Records an Amp of Tick Tock Clock in Super Mario 64 DS (USA) in the DeSmuME emulator while Mario is held in its
way, with what the Amp and Mario keep of it.

    python tools/measure_sm64ds_amp.py --rom ROM --state STATE --output ds_amp.zip

`STATE` is a savestate of Mario idle at the entrance of Tick Tock Clock. Mario is put back at the same point before
every control until the Amp shocks him, then left to the game. Needs the `desmume` Python package.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ds_amp_oracle import Amp, touches
from measure_sm64ds_clock import GEAR, open_game
import measure_sm64ds_motion as motion

ACTOR = 266
AMP = (("param", 0x8, 4, False), ("x", 0x5C, 4, True), ("y", 0x60, 4, True), ("z", 0x64, 4, True),
       ("yaw", 0x94, 2, True), ("offset_x", 0x410, 4, True), ("offset_y", 0x414, 4, True),
       ("offset_z", 0x418, 4, True), ("state", 0x420, 4, True), ("turn", 0x424, 4, True), ("orbit", 0x42C, 2, True),
       ("timer", 0x430, 1, False))
# Mario: his movement, how long he cannot be hurt, and his cylinder's height.
MARIO = (("x", 0x5C, 4, True), ("y", 0x60, 4, True), ("z", 0x64, 4, True), ("rise", 0xA8, 4, True),
         ("gravity", 0x9C, 4, True), ("speed", 0x98, 4, True), ("state", 0x370, 4, False),
         ("invincible", 0x6A0, 2, False), ("height", 0x2DC, 4, True))
ELECTROCUTE = 0x21071E4
# The height of the held point above the centre of the orbit, in units: level with the Amp, and where only the top or
# the bottom of its bob reaches.
SCENES = {"level": -40, "above": 45, "below": -195}
CONTROLS = 260
FALL = 0x4000


def record(emulator, saved):
    def read(address, size, signed):
        return int.from_bytes(bytes(emulator.memory.unsigned[address:address + size]), "little", signed=signed)

    def poke(address, value, size):
        for i, byte in enumerate((value & (1 << 8 * size) - 1).to_bytes(size, "little")):
            emulator.memory.write(address + i, address + i, 1, [byte])

    scenes = {}
    for name, above in SCENES.items():
        emulator.savestate.load_file(saved)
        for _ in range(30):
            emulator.cycle()
        node = GEAR + 0x28
        while read(node, 4, False):
            node = read(node, 4, False)
        actor = None
        while node and actor is None:
            found = read(node + 8, 4, False)
            if read(found + 0xC, 2, False) == ACTOR:
                actor = found
            node = read(node + 4, 4, False)
        sample = lambda: {
            "amp": {field: read(actor + offset, size, signed) for field, offset, size, signed in AMP},
            "mario": {field: read(motion.PLAYER + offset, size, signed) for field, offset, size, signed in MARIO}}
        first = sample()["amp"]
        radius = 0xB4000 if first["param"] & 2 else 0x168000
        # Where the orbit passes a quarter of a turn from where it begins.
        at = (first["x"] + radius, first["y"] + above * 4096, first["z"])
        samples = [sample()]
        shocked = None
        for control in range(CONTROLS):
            held = shocked is None
            if held:
                for field, value in zip("xyz", at):
                    poke(motion.PLAYER + motion.FIELDS[field][0], value, 4)
                for field in ("speed", "rise"):
                    poke(motion.PLAYER + motion.FIELDS[field][0], 0, 4)
            for _ in range(2):
                emulator.cycle()
            row = sample()
            row["held"] = held
            samples.append(row)
            if shocked is None and row["mario"]["state"] == ELECTROCUTE:
                shocked = control
            if shocked is not None and control > shocked + 110:
                break
        scenes[name] = {"at": at, "shocked": shocked, "samples": samples}
    return scenes


def amp_of(row):
    """The oracle's Amp as a sample shows it; its spin is not recorded."""
    amp = Amp(row["param"])
    amp.turn, amp.yaw, amp.orbit, amp.timer = row["turn"], row["yaw"], row["orbit"], row["timer"]
    amp.active = row["state"] == 1
    amp.offset = (row["offset_x"], row["offset_y"], row["offset_z"])
    return amp


def compare(scene):
    """Holds each update of the Amp against the oracle, and each shock against the contact the update began with.
    Returns the updates compared, the shocks and the differences."""
    samples, compared, shocks, differences = scene["samples"], 0, 0, []
    previous = samples[0]
    for control, row in enumerate(samples[1:], 1):
        before, after = previous["amp"], row["amp"]
        if after == before:
            continue
        amp = amp_of(before)
        looks = amp.update()
        foot = amp_of(before).cylinder((before["x"], before["y"], before["z"]))
        mario = previous["mario"]
        # The game places Mario's cylinder after it moves him and before the floor puts him back: one held at rest
        # has fallen by one control of gravity.
        y = scene["at"][1] - FALL if previous.get("held") else mario["y"]
        met = touches(foot, (mario["x"], y, mario["z"]), mario["height"])
        shock = looks and met and not mario["invincible"]
        if shock:
            amp.shocked()
            shocks += 1
        seen = amp_of(after)
        got = (seen.turn, seen.yaw, seen.orbit, seen.timer, seen.active, seen.offset)
        wanted = (amp.turn, amp.yaw, amp.orbit, amp.timer, amp.active, amp.offset)
        compared += 1
        if got != wanted or shock != (before["state"] == 1 and after["state"] == 0):
            differences.append((control, wanted, got))
        previous = row
    return compared, shocks, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="Idle at the entrance of Tick Tock Clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="mario-rl-sm64ds-", ignore_cleanup_errors=True) as folder:
        emulator, saved = open_game(args.rom, args.state, Path(folder))
        first = record(emulator, saved)
        second = record(emulator, saved)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"kind": "sm64ds_amp_from_the_game", "rom_sha256": digest(args.rom),
              "state_sha256": digest(args.state), "second_run_identical": first == second, "scenes": first}
    with ZipFile(args.output, "w") as archive:
        info = ZipInfo("recordings.json", date_time=(2026, 12, 4, 0, 0, 0))
        archive.writestr(info, json.dumps(report, separators=(",", ":")) + "\n", ZIP_DEFLATED, 9)
    print("second run identical", first == second)
    for name, scene in first.items():
        compared, shocks, differences = compare(scene)
        print(name, "shocked at", scene["shocked"], "compared", compared, "shocks", shocks, "differences",
              len(differences), differences[:3])


if __name__ == "__main__":
    main()
