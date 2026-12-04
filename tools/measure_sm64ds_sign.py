"""Compare a head-on approach to the Tick Tock Clock sign in the game and simulator."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest
from import_sm64ds import import_original_rom
from measure_sm64ds_clock import GEAR
from measure_sm64ds_motion import FIELDS, PLAYER, Game

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.build import native_build_target
from mario_rl.env import _find_library

START = (1494, -4710, -94)
FACING = 24576
CONTROLS = 22
UNITS_PER_METRE = 100


def sign_pose(game):
    def read(address, size=4, signed=False):
        raw = game.emulator.memory.unsigned[address:address + size]
        return int.from_bytes(bytes(raw), "little", signed=signed)

    node = GEAR + 0x28
    while read(node):
        node = read(node)
    while node:
        actor = read(node + 8)
        if read(actor + 0xC, 2) == 184:
            return {"position_fixed": [read(actor + offset, signed=True) for offset in (0x5C, 0x60, 0x64)],
                    "yaw": read(actor + 0x8E, 2, signed=True), "parameter": read(actor + 8)}
        node = read(node + 4)
    raise RuntimeError("Tick Tock Clock's sign is absent from the loaded actor list")


def game_walk(game):
    game.emulator.savestate.load_file(game.states["clock"])
    game.hold("")
    for _ in range(30):
        game.emulator.cycle()
    initial = sign_pose(game)
    for axis, units in zip("xyz", START):
        game.poke(PLAYER + FIELDS[axis][0], units * 4096, 4)
    for field in ("face", "heading"):
        game.poke(PLAYER + FIELDS[field][0], FACING, 2)
    for _ in range(8):
        game.emulator.cycle()
    game.hold("UR")
    samples = []
    for _ in range(CONTROLS):
        game.emulator.cycle()
        game.emulator.cycle()
        row = game.player()
        samples.append({key: row[key] for key in ("x", "y", "z", "face", "state", "wall_x", "wall_z")})
    return {"sign": initial, "samples": samples}


def simulator_walk(rom, path, library, signs):
    level, _, _ = import_original_rom(rom, signs=signs)
    x, y, z = (value / UNITS_PER_METRE for value in START)
    level["spawn"] = {"position": [x, y + 0.45, z], "yaw": math.tau * FACING / 65536}
    level["player_physics"]["ds_motion"] = True
    path.write_text(json.dumps(level), encoding="utf-8")
    diagonal = math.sqrt(0.5)
    action = np.array([[diagonal, -diagonal, 0, 0, 0]], dtype=np.float32)
    with BatchEnv(path, variant="star_1_stopped", num_envs=1, seed=0, library=library) as sim:
        for _ in range(4):
            sim.step(np.zeros_like(action))
        samples = []
        for _ in range(CONTROLS):
            sim.step(action)
            samples.append(sim.state()["position"])
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="DeSmuME state idle at the entrance of TTC")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    library = _find_library(args.native_library)
    with TemporaryDirectory(prefix="mario-rl-ds-sign-", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        game = Game(args.rom, {"clock": args.state}, folder)
        first, second = game_walk(game), game_walk(game)
        native = simulator_walk(args.rom, folder / "level.json", library, signs=True)
        control = simulator_walk(args.rom, folder / "level.json", library, signs=False)
    report = {"kind": "ds_ttc_idle_sign_comparison", "rom_sha256": digest(args.rom),
              "state_sha256": digest(args.state), "native_target": native_build_target(library),
              "native_library_sha256": digest(library),
              "player_start_ds_units": START, "game_controls": "UR", "control_rate_hz": 30,
              "second_run_identical": first == second, "game": first,
              "simulator_positions_m": native, "simulator_without_sign_positions_m": control}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
