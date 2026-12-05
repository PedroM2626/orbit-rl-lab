"""Record the reusable Tick Tock Clock tag and its lit Bob-omb."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_clock import GEAR
from measure_sm64ds_motion import FIELDS, Game
from measure_sm64ds_throw import place_player, read


def actors(game):
    node = GEAR + 0x28
    while read(game, node):
        node = read(game, node)
    result = {}
    while node:
        actor = read(game, node + 8)
        kind = read(game, actor + 0xC, 2)
        if kind in (357, 358) or (kind == 206 and read(game, actor + 8) == 4):
            result[kind] = actor
        node = read(game, node + 4)
    return result


def position(game, actor):
    return [read(game, actor + FIELDS[axis][0], signed=True) for axis in "xyz"]


def record(game):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    found = actors(game)
    tag, spawn = found[357], found[358]
    start, home = position(game, tag), position(game, spawn)
    outside = [start[0] + 440 * 4096, *start[1:]]
    samples = []
    for control in range(260):
        place_player(game, start if control < 35 or control >= 220 else outside)
        game.emulator.cycle()
        game.emulator.cycle()
        actor = actors(game).get(206)
        bomb = None
        if actor is not None:
            bomb = {"position_fixed": position(game, actor), "yaw": read(game, actor + 0x8E, 2, True),
                    "speed_fixed": read(game, actor + 0x98, signed=True),
                    "rise_fixed": read(game, actor + 0xA8, signed=True), "fuse": read(game, actor + 0x3EA, 2)}
        samples.append({"hold": read(game, tag + 0x10A, 2), "event": read(game, spawn + 0xD8), "bomb": bomb})
    return {"tag_fixed": start, "spawn_fixed": home, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    with TemporaryDirectory(prefix="mario-rl-ds-spawn-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        first, second = record(game), record(game)
    report = {"kind": "ds_ttc_enemy_spawner", "rom_sha256": digest(args.rom), "state_sha256": digest(args.state),
              "control_rate_hz": 30, "second_run_identical": first == second, **first}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
