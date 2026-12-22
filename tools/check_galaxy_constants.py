"""Read the constants of Mario and Luigi from Galaxy memory images and check the simulator's.

Both games keep one MarioConstTable per character (src/Game/Player/MarioConst.cpp in the
Petari decompilation). Each table is found by its first nine numbers, the launch speeds of the
jumps. The images come from tools/dump_game_memory.py and stay private. The defaults of
`GalaxyLuigi` in src/avatar.rs are compared with the Luigi table of Galaxy 1, and the fields that
Galaxy 2 changes are listed. Prints one JSON summary; the exit code is 1 if a default differs.

    python tools/check_galaxy_constants.py smg1=local_assets/re/smg1_mem1.bin
"""
import argparse
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
JUMPS = {"mario": (22, 26, 36, 24, 32, 15, 32, 22, 1), "luigi": (22, 26, 34.71, 24, 32, 15, 32, 22, 1)}
# Offset, type and the shift of Galaxy 2, which has one more inertia than Galaxy 1.
FIELDS = {
    "third_jump": (0x008, "f", 0), "jump_gravity": (0x024, "f", 0), "long_jump_gravity": (0x038, "f", 0),
    "wall_jump_gravity": (0x040, "f", 0), "walk_speed": (0x224, "f", 0), "inertia_stop": (0x228, "f", 0),
    "inertia_max": (0x22C, "f", 0), "inertia_release": (0x238, "f", 0), "inertia_squat": (0x23C, "f", 0),
    "inertia_slip": (0x240, "f", 0), "inertia_after_jump": (0x248, "f", 4), "inertia_start": (0x250, "f", 4),
    "inertia_over_speed": (0x254, "f", 4), "turn_step": (0x25C, "f", 4), "turn_gentle_step": (0x264, "f", 4),
    "slow_start_frames": (0x27E, "H", 4), "ready_frames": (0x2C0, "H", 4),
}


def table(image, who):
    head = struct.pack(">9f", *JUMPS[who])
    start = image.find(head)
    if start < 0:
        raise ValueError(f"no table of {who} in the image")
    return start


def constants(image, who):
    """The fields of one character; Galaxy 2 is known by its longer table."""
    start = table(image, who)
    over = struct.unpack_from(">f", image, start + 0x254)[0]
    second = abs(over - 0.8) > 1e-4
    out = {}
    for name, (offset, kind, shift) in FIELDS.items():
        value = struct.unpack_from(">" + kind, image, start + offset + (shift if second else 0))[0]
        out[name] = round(value, 5) if kind == "f" else value
    return ("SB4E01" if second else "RMGE01"), out


def defaults(source):
    """The defaults of `GalaxyLuigi` that are one number."""
    body = source.split("impl Default for GalaxyLuigi", 1)[1].split("\n}\n", 1)[0]
    return {name: float(value) for name, value in re.findall(r"(\w+): ([\d.]+),", body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="NAME=IMAGE, one per game")
    parser.add_argument("--source", type=Path, default=ROOT / "src/avatar.rs")
    args = parser.parse_args()
    rust = defaults(args.source.read_text(encoding="utf-8"))
    report, wrong = {}, False
    for item in args.images:
        name, path = item.split("=", 1)
        image = Path(path).read_bytes()
        game, mario = constants(image, "mario")
        _, luigi = constants(image, "luigi")
        differs = {k: [rust[k], v] for k, v in luigi.items() if k in rust and abs(rust[k] - v) > 1e-4}
        wrong |= game == "RMGE01" and bool(differs)
        report[name] = dict(game=game, mario=mario, luigi=luigi, checked=sum(k in rust for k in luigi),
                            differs_from_simulator=differs)
    print(json.dumps(report, indent=1))
    return int(wrong)


if __name__ == "__main__":
    raise SystemExit(main())
