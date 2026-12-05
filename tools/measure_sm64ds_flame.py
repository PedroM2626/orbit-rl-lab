"""Record Tick Tock Clock's Flame Chomp firing at a player held in place."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_clock import GEAR
from measure_sm64ds_motion import FIELDS, Game
from measure_sm64ds_throw import place_player, read

SCENES = {"front": (0, 0, 630), "diagonal": (500, -25, 175)}


def find_actors(game):
    """Read only the emitter and its fire actors from the current actor list."""
    node = GEAR + 0x28
    while read(game, node):
        node = read(game, node)
    actors = {}
    while node:
        actor = read(game, node + 8)
        kind = read(game, actor + 0xC, 2)
        if kind in (270, 271):
            actors[kind] = actor
        node = read(game, node + 4)
    return actors


def position(game, actor):
    return [read(game, actor + FIELDS[axis][0], signed=True) for axis in "xyz"]


def record(game, offset):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    actor = find_actors(game)[270]
    home = position(game, actor)
    start = [coordinate + delta * 4096 for coordinate, delta in zip(home, offset)]
    samples = []
    for _ in range(220):
        place_player(game, start)
        game.emulator.cycle()
        game.emulator.cycle()
        phase = read(game, actor + 0x3A0)
        projectile = find_actors(game).get(271)
        fire = None
        if projectile is not None:
            fire = {"position_fixed": position(game, projectile),
                    "yaw": read(game, projectile + 0x8E, 2, True),
                    "timer": read(game, projectile + 0x32C, 1),
                    "rise_fixed": read(game, projectile + 0xA8, signed=True)}
        samples.append({"yaw": read(game, actor + 0x8E, 2, True),
                        "timer": read(game, actor + 0x3AC, 1),
                        "spit_frame": read(game, actor + 0x398) if phase == 1 else None,
                        "following": bool(read(game, actor + 0x3A4)),
                        "player_state": game.player()["state"], "fire": fire})
    return {"home_fixed": home, "player_start_fixed": start, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")

    with TemporaryDirectory(prefix="mario-rl-ds-flame-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        first, second = ({name: record(game, off) for name, off in SCENES.items()} for _ in range(2))
    report = {"kind": "ds_ttc_flame_chomp", "rom_sha256": digest(args.rom), "state_sha256": digest(args.state),
              "control_rate_hz": 30, "second_run_identical": first == second, "scenes": first}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
