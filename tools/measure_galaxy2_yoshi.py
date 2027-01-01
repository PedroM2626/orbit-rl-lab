"""Record 60 Hz Dolphin telemetry of Mario riding Yoshi in Super Mario Galaxy 2 (SB4E01).

Loads a saved state of Double Time, follows the recorded inputs to the cage of Yoshi's egg,
breaks it, hatches and mounts him, and then branches controlled inputs: runs, stops, turns,
running jumps, double jumps, spins, crouches and ledges. The bank and the recording come from
the smg-rl project and are only read. Raw traces stay under `local_assets/` (ignored by Git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

from dolphin_robustness import open_dolphin  # noqa: E402
from measure_galaxy2_cloud_mario import sample_frame  # noqa: E402

STATE, PIVOT = "human-anchor-066.state", 817
# Out of the cage, over to the egg and onto Yoshi.
MOUNT = [(25, ("a",)), (1, ("spin",)), (45, ()), (12, ("s",)), (24, ("s", "jump")), (110, ())]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def programs(way):
    """Branches whose run goes along `way`; `back` is the other way."""
    flip = {"w": "s", "s": "w", "a": "d", "d": "a"}
    back = tuple(flip[k] for k in way)
    side = {"w": "d", "s": "a", "a": "w", "d": "s"}[way[0]],
    return {
        "walk_run": [(60, way), (40, ())],
        "stop_start": [(30, way), (12, ()), (30, way), (30, ())],
        "turn_back": [(45, way), (60, back), (30, ())],
        "turn_side": [(40, way), (45, side), (30, ())],
        "run_jump": [(24, way), (2, (*way, "jump")), (70, way), (30, ())],
        "run_jump_hold": [(24, way), (110, (*way, "jump")), (40, ())],
        "jump_steer": [(2, ("jump",)), (30, way), (30, back), (40, ())],
        "double_jump": [(2, ("jump",)), (48, ()), (2, ("jump",)), (80, ())],
        "double_jump_run": [(20, way), (2, (*way, "jump")), (48, way), (2, (*way, "jump")), (80, way)],
        "spin": [(2, ("spin",)), (80, ())],
        "run_spin": [(24, way), (2, (*way, "spin")), (60, way)],
        "air_spin": [(16, ("jump",)), (2, ("spin",)), (90, ())],
        "crouch": [(40, ("crouch",)), (20, ())],
        "run_crouch": [(30, way), (40, (*way, "crouch")), (30, ())],
        "crouch_jump": [(20, ("crouch",)), (2, ("crouch", "jump")), (100, ())],
        "run_crouch_jump": [(24, way), (2, (*way, "crouch", "jump")), (100, way)],
        "pound": [(16, ("jump",)), (2, ()), (20, ("crouch",)), (60, ())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-bank", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--way", default="w", help="Keys of the run, such as `w` or `wa`")
    parser.add_argument("--probe", action="store_true", help="Only run 90 frames each way")
    parser.add_argument("--start", default="", help="Inputs before the branches, such as `30:w,20:`")
    parser.add_argument("--part", default="0/1", help="Record every n-th branch, such as `0/2` and `1/2`")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bank = json.loads((args.anchor_bank / "bank.json").read_text(encoding="utf-8"))
    entry = next(e for e in bank["entries"] if e["file"] == STATE)
    state = args.anchor_bank / STATE
    if digest(state) != entry["sha256"] or digest(args.demo / "manifest.json") != bank["source_manifest_sha256"]:
        raise SystemExit("The state or the recording is not the verified one")
    inputs = [json.loads(line) for line in (args.demo / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    with TemporaryDirectory(prefix="orbit-yoshi-60hz-", ignore_cleanup_errors=True) as folder:
        emulator, _, _ = open_dolphin("twisty", Path(folder), 0, frame_skip=1, capture="cpu")
        try:
            emulator.load_state(state)
            for item in inputs[entry["human_sample"]:PIVOT]:
                for _ in range(item["duration_frames"]):
                    emulator.advance(tuple(item["controls"]))
            way = [(int(n), tuple(keys)) for n, keys in (p.split(":") for p in args.start.split(",") if p)]
            for frames, keys in MOUNT + way:
                for _ in range(frames):
                    emulator.advance(keys)
            base = sample_frame(emulator, {}, ())
            actor = emulator.memory.sample().actor
            print("start", base["pos"], "mode", base["player_mode"], "grounded", base["grounded"], flush=True)
            marker = Path(folder) / "base.state"
            emulator.save_state(marker)
            runs = ({f"probe_{k}": [(90, tuple(k))] for k in ("w", "a", "s", "d", "wa", "wd", "sa", "sd")}
                    if args.probe else programs(tuple(args.way)))
            part, parts = map(int, args.part.split("/"))
            runs = dict(list(runs.items())[part::parts])
            result = {"game": "SB4E01", "course": "double-time", "hz": 60, "actor": hex(actor), "base": base,
                      "start": args.start, "way": args.way, "branches": {}}
            for name, phases in runs.items():
                emulator.load_state(marker)
                rows = [sample_frame(emulator, {}, ())]
                try:
                    for frames, keys in phases:
                        for _ in range(frames):
                            emulator.advance(keys)
                            rows.append(sample_frame(emulator, {}, keys))
                except (struct.error, RuntimeError, OSError) as error:
                    print(name, "stopped:", error, flush=True)
                result["branches"][name] = rows
                air = next((i for i, r in enumerate(rows) if not r["grounded"]), None)
                print(name, len(rows), "frames, first in the air", air, "end", rows[-1]["pos"],
                      "mode", rows[-1]["player_mode"], flush=True)
        finally:
            emulator.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
