"""Record a Flame Chomp hit and the player's burn motion on a flat TTC floor."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_motion import CLASSES, FIELDS, PLAYER, Game
from measure_sm64ds_throw import place_player, read

BURN_FIRE = "0x21071fc"
PLAYER_HEALTH = 0x02090A00
CONTACT_POINT = (400, -2330, 430)
FLAT_POINT = (-1600, -4710, 500)


def start_burn(game, floor_class):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    if floor_class is not None:
        # Change only the class bits of the 12 static TTC CLPS entries in the loaded game.
        for index in range(12):
            address = CLASSES + 8 * index
            game.poke(address, (read(game, address) & ~0x7000) | floor_class << 12, 4)
    for _ in range(30):
        game.emulator.cycle()
    for control in range(250):
        place_player(game, [part * 4096 for part in CONTACT_POINT])
        game.emulator.cycle()
        game.emulator.cycle()
        if game.player()["state"] == BURN_FIRE:
            return control + 1
    raise RuntimeError("The Flame Chomp did not burn the player")


def record(game, maneuver, floor_class=None):
    hit_control = start_burn(game, floor_class)
    origin = [part * 4096 for part in FLAT_POINT]
    for axis, coordinate in zip("xyz", origin):
        game.poke(PLAYER + FIELDS[axis][0], coordinate, 4)
    for field in ("face", "heading"):
        game.poke(PLAYER + FIELDS[field][0], 0, 2)

    health_before = read(game, PLAYER_HEALTH, 2)
    rows = []
    for control in range(1, 91):
        buttons = ""
        if maneuver:
            if 27 <= control <= 28:
                buttons = "B"
            elif 44 <= control <= 58:
                buttons = "R"
        game.hold(buttons)
        # Keep the small per-control displacement on the same flat stretch of floor.
        for axis, coordinate in zip(("x", "z"), (origin[0], origin[2])):
            game.poke(PLAYER + FIELDS[axis][0], coordinate, 4)
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        rows.append({"state": row["state"], "step": read(game, PLAYER + 0x6E3, 1),
                     "work": read(game, PLAYER + 0x6E5, 1), "timer": row["timer"],
                     "health_raw": read(game, PLAYER_HEALTH, 2), "speed_fixed": row["speed"],
                     "rise_fixed": row["rise"], "face": row["face"], "wanted": row["stick"],
                     "offset_fixed": [row[axis] - value for axis, value in zip("xyz", origin)],
                     "buttons": buttons})
        if row["state"] != BURN_FIRE:
            return {"hit_control": hit_control, "health_before": health_before, "samples": rows,
                    **({"floor_class": floor_class} if floor_class is not None else {})}
    raise RuntimeError("The player did not finish the burn in the capture interval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    with TemporaryDirectory(prefix="mario-rl-ds-burn-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        first, second = ({"neutral": record(game, False), "jump_and_turn": record(game, True),
                          "class_one": record(game, False, floor_class=1)} for _ in range(2))
    report = {"kind": "ds_ttc_fire_burn", "rom_sha256": digest(args.rom), "state_sha256": digest(args.state),
              "control_rate_hz": 30, "second_run_identical": first == second, "scenes": first}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
