"""Record the player's flight and recovery after the Tick Tock Clock throw."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_clock import GEAR
from measure_sm64ds_motion import FIELDS, PLAYER, Game


def read(game, address, size=4, signed=False):
    return int.from_bytes(bytes(game.emulator.memory.unsigned[address:address + size]), "little", signed=signed)


def actor_address(game):
    node = GEAR + 0x28
    while read(game, node):
        node = read(game, node)
    while node:
        actor = read(game, node + 8)
        if read(game, actor + 0xC, 2) == 238:
            return actor
        node = read(game, node + 4)
    raise RuntimeError("Tick Tock Clock's thrower was not found in the loaded actor list")


def prepare(game):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    actor = actor_address(game)
    home = [read(game, actor + FIELDS[axis][0], signed=True) for axis in "xyz"]
    return actor, home


def place_player(game, start):
    for axis, value in zip("xyz", start):
        game.poke(PLAYER + FIELDS[axis][0], value, 4)
    for field in ("speed", "rise"):
        game.poke(PLAYER + FIELDS[field][0], 0, 4)


def record(game):
    _, home = prepare(game)
    start = [v + offset * 4096 for v, offset in zip(home, (0, 60, 450))]
    place_player(game, start)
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


def record_motion(game):
    phases = {0x211EDA8: "wander", 0x211EDC8: "chase", 0x211ED98: "grab", 0x211EDB8: "pause"}
    scenes = {}
    for name, offset, controls in (("pursuit", (0, 60, 450), 145), ("outside_range", (0, 0, 1050), 25)):
        actor, home = prepare(game)
        start = [v + delta * 4096 for v, delta in zip(home, offset)]
        place_player(game, start)
        samples = []
        launched = False
        for _ in range(controls):
            if name == "pursuit" and launched:
                # Keep the actor visible after launch so the grab animation can finish.
                place_player(game, start)
            game.emulator.cycle()
            game.emulator.cycle()
            player = game.player()
            launched |= player["state"] == "Hurt"
            samples.append({
                "phase": phases[read(game, actor + 0x3FC)],
                "position_fixed": [read(game, actor + FIELDS[axis][0], signed=True) for axis in "xyz"],
                "yaw": read(game, actor + 0x8E, 2, True), "target": read(game, actor + 0x420, 2, True),
                "turn_rate": read(game, actor + 0x422, 2, True), "timer": read(game, actor + 0x100, 2),
                "player_state": player["state"],
            })
        scenes[name] = {"home_fixed": home, "player_start_fixed": start, "samples": samples}
    return {"scenes": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor-motion", action="store_true", help="Record patrol, chase, grab and pause")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    with TemporaryDirectory(prefix="mario-rl-ds-throw-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        capture = record_motion if args.actor_motion else record
        first, second = capture(game), capture(game)
    kind = "ds_ttc_thrower_motion" if args.actor_motion else "ds_ttc_throw_and_recovery"
    report = {"kind": kind, "rom_sha256": digest(args.rom),
              "state_sha256": digest(args.state), "control_rate_hz": 30,
              "second_run_identical": first == second, **first}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
