"""Record the player's flight and recovery after the Tick Tock Clock throw."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_clock import GEAR
from measure_sm64ds_motion import FIELDS, PLAYER, Game


def actor_home(game):
    def read(address, size=4, signed=False):
        return int.from_bytes(bytes(game.emulator.memory.unsigned[address:address + size]), "little", signed=signed)

    node = GEAR + 0x28
    while read(node):
        node = read(node)
    while node:
        actor = read(node + 8)
        if read(actor + 0xC, 2) == 238:
            return [read(actor + FIELDS[axis][0], signed=True) for axis in "xyz"]
        node = read(node + 4)
    raise RuntimeError("Tick Tock Clock's thrower was not found in the loaded actor list")


def record(game):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    start = [v + offset * 4096 for v, offset in zip(actor_home(game), (0, 60, 450))]
    for axis, value in zip("xyz", start):
        game.poke(PLAYER + FIELDS[axis][0], value, 4)
    for field in ("speed", "rise"):
        game.poke(PLAYER + FIELDS[field][0], 0, 4)

    samples = []
    for control in range(240):
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        if row["state"] == "Hurt" and row["rise"] == 0x70000 and not samples:
            launch = control + 1
        elif not samples:
            continue
        samples.append({key: row[key] for key in ("x", "y", "z", "rise", "speed", "heading", "face", "state")})
        if row["state"] != "Hurt":
            return {"placed_at_fixed": start, "launch_control": launch, "samples": samples}
    raise RuntimeError("The actor did not throw the player and finish the recovery within the capture interval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    with TemporaryDirectory(prefix="mario-rl-ds-throw-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        first, second = record(game), record(game)
    report = {"kind": "ds_ttc_throw_and_recovery", "rom_sha256": digest(args.rom),
              "state_sha256": digest(args.state), "control_rate_hz": 30,
              "second_run_identical": first == second, **first}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
