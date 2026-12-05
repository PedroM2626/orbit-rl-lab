"""Record SM64DS HasLowCeiling threshold, St_BurnFire on a 19.4 deg TTC slope,
and moving mechanism floor classes in DeSmuME."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_metadata import digest
from measure_sm64ds_burn import BURN_FIRE, PLAYER_HEALTH, start_burn
from measure_sm64ds_clock import GEAR, KINDS, SETTING
from measure_sm64ds_motion import FIELDS, PLAYER, Game
from measure_sm64ds_throw import place_player, read

CUBE_HALF_Y = 195.0
CUBE_FLOOR_POS = (-730, -4710, -730)
SLOPE_POS = (-1833, -1200, 0)
GEAR_POS = (1455, -2030, -853)
CUBE_TOP_POS = (-730, -3900, -730)


def find_actors(game):
    node = GEAR + 0x28
    while read(game, node, 4, False):
        node = read(game, node, 4, False)
    found = {}
    while node:
        actor = read(game, node + 8, 4, False)
        number = read(game, actor + 0xC, 2, False)
        if number in KINDS:
            pos = [read(game, actor + 0x5C + 4 * i, 4, True) / 4096.0 for i in range(3)]
            found.setdefault(KINDS[number], []).append((actor, pos))
        node = read(game, node + 4, 4, False)
    return found


def record_low_ceiling(game, cube_addr):
    heights = {}
    for h_units in (149.9, 150.0, 150.1, 151.0):
        game.emulator.savestate.load_file(game.states["clock"])
        game.hold("c")
        game.poke(SETTING, 3, 1)
        place_player(game, [part * 4096 for part in CUBE_FLOOR_POS])
        cube_y = int(round((CUBE_FLOOR_POS[1] + h_units + CUBE_HALF_Y) * 4096))
        after_release = []
        for ctrl in range(40):
            if ctrl == 15:
                game.hold("")
            game.poke(cube_addr + 0x60, cube_y, 4)
            game.poke(cube_addr + 0x90, 0, 2)
            game.emulator.cycle()
            game.poke(cube_addr + 0x60, cube_y, 4)
            game.poke(cube_addr + 0x90, 0, 2)
            game.emulator.cycle()
            if ctrl >= 15:
                after_release.append(game.player()["state"])
        heights[f"{h_units:.1f}"] = {
            "clearance_units": h_units,
            "first_after_release": after_release[0],
            "final_state": after_release[-1],
            "stayed_crouched": all(state == "Crouch" for state in after_release),
        }

    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("c")
    game.poke(SETTING, 3, 1)
    place_player(game, [part * 4096 for part in CUBE_FLOOR_POS])
    cube_y = int(round((CUBE_FLOOR_POS[1] + 130.0 + CUBE_HALF_Y) * 4096))
    crawl_states = []
    for ctrl in range(45):
        if ctrl == 12:
            game.hold("Uc")
        elif ctrl == 25:
            game.hold("")
        game.poke(cube_addr + 0x60, cube_y, 4)
        game.poke(cube_addr + 0x90, 0, 2)
        game.emulator.cycle()
        game.poke(cube_addr + 0x60, cube_y, 4)
        game.poke(cube_addr + 0x90, 0, 2)
        game.emulator.cycle()
        crawl_states.append(game.player()["state"])
    return {
        "heights": heights,
        "crawl_130": {
            "clearance_units": 130.0,
            "entered_crawl": "Crawl" in crawl_states[12:25],
            "final_state": crawl_states[-1],
            "stood_up": any(state in ("Wait", "Walk") for state in crawl_states[12:]),
        },
    }


def record_slope_burn(game, face):
    hit_control = start_burn(game, None)
    origin = [part * 4096 for part in SLOPE_POS]
    for axis, coordinate in zip("xyz", origin):
        game.poke(PLAYER + FIELDS[axis][0], coordinate, 4)
    for field in ("face", "heading"):
        game.poke(PLAYER + FIELDS[field][0], face & 0xFFFF, 2)
    health_before = read(game, PLAYER_HEALTH, 2)
    rows = []
    for control in range(1, 33):
        game.hold("")
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        rows.append({
            "control": control,
            "state": row["state"],
            "step": read(game, PLAYER + 0x6E3, 1),
            "work": read(game, PLAYER + 0x6E5, 1),
            "timer": row["timer"],
            "health_raw": read(game, PLAYER_HEALTH, 2),
            "speed_fixed": row["speed"],
            "rise_fixed": row["rise"],
            "normal_y": row["normal_y"],
            "floor_class": row["floor_class"],
            "collision": row["collision"],
            "offset_fixed": [row[axis] - value for axis, value in zip("xyz", origin)],
        })
        if row["state"] != BURN_FIRE:
            break
    return {
        "hit_control": hit_control,
        "face": face,
        "health_before": health_before,
        "origin_units": list(SLOPE_POS),
        "samples": rows,
    }


def record_moving_classes(game, gear_addr, cube_addr):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    game.poke(SETTING, 0, 1)
    place_player(game, [part * 4096 for part in GEAR_POS])
    gear_rows = []
    for ctrl in range(25):
        if ctrl == 10:
            game.hold("U")
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        gear_rows.append({
            "control": ctrl,
            "state": row["state"],
            "floor_class": row["floor_class"],
            "normal_y": row["normal_y"],
            "position_fixed": [row["x"], row["y"], row["z"]],
            "gear_yaw": read(game, gear_addr + 0x8E, 2, True),
        })

    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    game.poke(SETTING, 1, 1)
    place_player(game, [part * 4096 for part in CUBE_TOP_POS])
    cube_rows = []
    for ctrl in range(20):
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        cube_rows.append({
            "control": ctrl,
            "state": row["state"],
            "floor_class": row["floor_class"],
            "normal_y": row["normal_y"],
            "y_fixed": row["y"],
            "cube_angle": read(game, cube_addr + 0x90, 2, True),
        })
    return {"gear_slow": gear_rows, "cube_fast": cube_rows}


def capture(game):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    actors = find_actors(game)
    cube_addr = min(actors["cube"], key=lambda item: abs(item[1][0] + 730) + abs(item[1][2] + 730))[0]
    gear_addr = min(actors["gear"], key=lambda item: abs(item[1][0] - 1455) + abs(item[1][2] + 853))[0]
    return {
        "has_low_ceiling": record_low_ceiling(game, cube_addr),
        "slope_burn": {
            "uphill": record_slope_burn(game, -32768),
            "downhill": record_slope_burn(game, 0),
        },
        "moving_floor_classes": record_moving_classes(game, gear_addr, cube_addr),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    with TemporaryDirectory(prefix="mario-rl-ds-slope-ceil-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, {"clock": args.state}, Path(folder))
        first = capture(game)
        second = capture(game)
    report = {
        "kind": "ds_ttc_slope_burn_ceiling_moving",
        "rom_sha256": digest(args.rom),
        "state_sha256": digest(args.state),
        "control_rate_hz": 30,
        "second_run_identical": first == second,
        "scenes": first,
    }
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
