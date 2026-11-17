"""Record native libsm64 movement on static imported collision, with no window."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl.reference import SM64Reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("roms/baserom.us.z64"))
    parser.add_argument("--level", type=Path, default=Path("levels/ttc_sm64_static.json"))
    parser.add_argument("--variant", default="")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--jump-at", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("runs/sm64_reference.jsonl"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with SM64Reference(args.level, args.rom, args.variant, library=args.library) as world:
        records = [world.state()]
        for step in range(args.steps):
            records.append(world.tick([0, 0, int(step == args.jump_at), 0, 0]))
        args.output.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf8")
        settled = records[min(max(0, args.jump_at), len(records) - 1)]["position"][1]
        jump_peak = max(row["position"][1] for row in records[min(max(0, args.jump_at + 1), len(records) - 1):])
        print(json.dumps({"backend": "libsm64_reference", "records": len(records), "rom_sha1": world.rom_sha1,
                          "idle_feet_y": settled, "jump_peak_feet_y": jump_peak, "jump_rise_m": jump_peak - settled,
                          "final": records[-1], "output": str(args.output)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
