"""Save the main memory of a running Galaxy game for static analysis.

Loads the course's entry state in the project's Dolphin bridge and reads MEM1
(0x80000000 to 0x81800000) through the same read-only memory interface as the
telemetry. The executable is loaded there, so the image serves as a raw PowerPC
binary for tools/ghidra_galaxy.py. The image comes from the user's own disc and
must stay under local_assets/ (ignored by Git).

Run with the smg-rl environment:
    python tools/dump_game_memory.py twisty local_assets/re/smg2_mem1.bin
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

BASE, SIZE, CHUNK = 0x80000000, 0x01800000, 0x10000


def dump(course, output):
    from dolphin_robustness import open_dolphin

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        emulator, slot, _ = open_dolphin(course, Path(tmp) / "run", 0)
        try:
            emulator.load_slot(slot)
            emulator.advance(())
            reader = emulator.memory.reader
            image = b"".join(reader.read_bytes(BASE + at, CHUNK) for at in range(0, SIZE, CHUNK))
            game = emulator.memory.profile.game_id
        finally:
            emulator.close()
    with output.open("xb") as stream:
        stream.write(image)
    info = dict(course=course, game=game, base=hex(BASE), size=len(image),
                sha256=hashlib.sha256(image).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("course", choices=("sweet-sweet", "twisty", "center"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(dump(args.course, args.output.resolve())))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
