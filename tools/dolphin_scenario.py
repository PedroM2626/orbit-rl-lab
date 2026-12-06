"""Record Mario's movement in Dolphin for a scripted sequence of inputs.

Requires the author's smg-rl checkout and its native Dolphin build (see compare_dolphin.py).
A scenario is a list of phases `[decisions, [keys...]]`. A decision defaults to two Wii frames,
one native control at 30 Hz. Pass `--frames-per-decision 1` to sample every Wii frame.
Keys are those of compare_dolphin.controls: w a s d jump crouch spin. The Wii inputs
are camera-relative, so `w` is the course's forward heading.

  python tools/dolphin_scenario.py --course sweet-sweet --scenario '[[10,[]],[20,["w"]],[1,["w","jump"]],[40,[]]]' --output out.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from compare_dolphin import COURSES, ROMS  # noqa: E402

KEYS = {"w": "w", "a": "a", "s": "s", "d": "d", "jump": "jump", "crouch": "crouch", "spin": "spin"}
# SB4E01 MarioModule::getStickP follows MarioActor+0x584 to the Mario object
# and returns its processed stick amplitude at +0x1c8. Verify the accessor
# before using the layout; the original harness also checks the game's signature.
STICK_ACCESSOR = bytes.fromhex("80630004 80630584 c02301c8 4e800020")
RAIL_MOVE_OBJ_VTABLE_USA = 0x80588980


def sweet_entrance_conveyors(memory):
    """Find the six RailMoveObj actors on Sweet Sweet's first straight rail."""
    ranges = [(0x80000000, 0x1800000)]
    if memory.reader.mem2 is not None:
        ranges.append((0x90000000, 0x4000000))
    candidates = []
    vtable = struct.pack(">I", RAIL_MOVE_OBJ_VTABLE_USA)
    for base, size in ranges:
        ram = memory.reader.read_bytes(base, size)
        start = ram.find(vtable)
        while start != -1:
            if start % 4 == 0 and start + 0xA4 <= size:
                x, y, z = struct.unpack_from(">3f", ram, start + 0x0C)
                if (abs(x + 30) < 0.01 and abs(y + 150) < 0.01
                        and -9375.1 <= z <= 225.1):
                    actor = base + start
                    mover, = struct.unpack_from(">I", ram, start + 0xA0)
                    if (any(address <= mover <= address + length - 0x38 for address, length in ranges)
                            and memory.pointer(mover + 0x10) == actor):
                        coordinate, = struct.unpack(">f", memory.reader.read_bytes(mover + 0x34, 4))
                        candidates.append((coordinate, actor))
            start = ram.find(vtable, start + 1)
    if len(candidates) != 6:
        raise RuntimeError(f"Expected six live Sweet Sweet entrance conveyors, found {len(candidates)}")
    candidates.sort()
    if any(abs(coordinate - i * 1600) > 0.1 for i, (coordinate, _) in enumerate(candidates)):
        raise RuntimeError("Sweet Sweet conveyors have unexpected start coordinates")
    return candidates


def read_sweet_conveyors(memory, actors):
    rows = []
    for coordinate, actor in actors:
        position = struct.unpack(">3f", memory.reader.read_bytes(actor + 0x0C, 12))
        clipped = bool(memory.reader.read_bytes(actor + 0x6F, 1)[0])
        rows.append({"start_coordinate_cm": coordinate, "position_cm": position, "clipped": clipped})
    return rows


def sweet_conveyor_support(memory, mario_actor, conveyors):
    """Return the captured rail coordinate of the actor owning the ground triangle."""
    mario = memory.pointer(mario_actor + memory.profile.mario_offset)
    triangle = memory.u32(mario + 0x464)
    if not triangle:
        return None
    parts = memory.u32(triangle)
    if not parts:
        return None
    return next((coordinate for coordinate, actor in conveyors
                 if memory.pointer(actor + 0x78) == parts), None)


def read_stick_amplitude(memory, actor):
    stick = memory.pointer(actor + 0x584) + 0x1C8
    amplitude, = struct.unpack(">f", memory.reader.read_bytes(stick, 4))
    if not math.isfinite(amplitude) or not 0.0 <= amplitude <= 1.001:
        raise RuntimeError(f"Unexpected Galaxy 2 stick amplitude: {amplitude}")
    return round(amplitude, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    parser.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "local_assets/dolphin_bridge/manifest.json")
    parser.add_argument("--dolphin", type=Path, help="Use a local native Dolphin executable")
    parser.add_argument("--rom", type=Path, help="Use a local disc image for the selected course")
    parser.add_argument("--course", choices=COURSES, default="sweet-sweet")
    parser.add_argument("--slot", type=int)
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="D3D")
    parser.add_argument("--scenario", required=True, help="JSON list of [decisions, [keys]] or a file holding it")
    parser.add_argument("--frames-per-decision", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stick-scale", type=float, default=1.0,
                        help="Scale the four Nunchuk stick bindings in a temporary input profile")
    parser.add_argument("--read-stick", action="store_true",
                        help="Record the processed stick amplitude from the verified SB4E01 accessor")
    parser.add_argument("--read-sweet-conveyors", action="store_true",
                        help="Record the six entrance conveyors in Sweet Sweet on Galaxy 1 USA")
    args = parser.parse_args()
    if not 0.0 <= args.stick_scale <= 1.0:
        parser.error("--stick-scale must be between 0 and 1")
    text = args.scenario
    if Path(text).is_file():
        text = Path(text).read_text(encoding="utf-8")
    phases = json.loads(text)
    config_file, default_slot, expected_stage, _, _ = COURSES[args.course]
    slot = default_slot if args.slot is None else args.slot
    sys.path[:0] = [str(args.harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl import background
    from smg_rl.native import NativeDolphin

    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    if args.read_stick and game_id != "SB4E01":
        parser.error("--read-stick supports only SB4E01 (Galaxy 2 USA)")
    if args.read_sweet_conveyors and (args.course != "sweet-sweet" or game_id != "RMGE01"):
        parser.error("--read-sweet-conveyors requires Sweet Sweet on RMGE01 (Galaxy 1 USA)")
    if args.dolphin is None:
        manifest = json.loads(args.manifest.read_text())
        executable = manifest["executable"]
        native_identity = {"dolphin_archive_sha256": manifest["sha256"]}
    else:
        executable = str(args.dolphin.resolve())
        native_identity = {"dolphin_executable_sha256": hashlib.sha256(args.dolphin.read_bytes()).hexdigest()}
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    cfg["paths"].update(dolphin=executable, rom=str((args.rom or ROOT / "roms" / ROMS[game_id]).resolve()),
                        assets=str(args.states.resolve()),
                        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
                        runs=str(args.output.resolve().parent))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=args.frames_per_decision, graphics_backend=args.graphics,
                           startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot
    result = {"course": args.course, "slot": slot, "state_sha256": state_hash, "phases": phases,
              **native_identity, "frames_per_decision": args.frames_per_decision, "samples": []}
    dolphin = None
    temporary = None
    original_worker = background.prepare_worker
    try:
        if args.stick_scale != 1.0:
            temporary = TemporaryDirectory(prefix="orbit-partial-stick-", ignore_cleanup_errors=True)
            cfg["paths"]["user"] = str(Path(temporary.name) / "template")
            result["stick_binding_scale"] = args.stick_scale

            def prepare_worker(*worker_args, **worker_options):
                root = original_worker(*worker_args, **worker_options)
                bindings = root / "Config/WiimoteNew.ini"
                lines = bindings.read_text(encoding="utf-8").splitlines()
                scaled = [f"{line} * {args.stick_scale}" if line.startswith("Nunchuk/Stick/") else line
                          for line in lines]
                if sum(before != after for before, after in zip(lines, scaled)) != 4:
                    raise RuntimeError("Expected four Nunchuk stick bindings in the private profile")
                bindings.write_text("\n".join(scaled) + "\n", encoding="utf-8")
                return root

            background.prepare_worker = prepare_worker
        dolphin = NativeDolphin(cfg)
        if args.read_stick and dolphin.memory.reader.read_bytes(0x803EEFE0, 16) != STICK_ACCESSOR:
            raise RuntimeError("Galaxy 2 stick accessor does not match the SB4E01 layout")
        initial = dolphin.memory.sample()
        if initial.stage != expected_stage:
            raise RuntimeError(f"Savestate must use {expected_stage}")
        result["initial"] = initial.to_dict()
        conveyors = sweet_entrance_conveyors(dolphin.memory) if args.read_sweet_conveyors else []
        if conveyors:
            result["initial_sweet_conveyors"] = read_sweet_conveyors(dolphin.memory, conveyors)
        start = initial.position
        index = 0
        for decisions, keys in phases:
            for _ in range(decisions):
                dolphin.advance(tuple(KEYS[k] for k in keys))
                sample = dolphin.memory.sample()
                row = {
                    "decision": index, "keys": list(keys), "position_cm": [round(v - s, 4) for v, s in zip(sample.position, start)],
                    "grounded": sample.grounded, "nerve": sample.actor_nerve, "frame": sample.scene_frame}
                if args.read_stick:
                    row["stick_amplitude"] = read_stick_amplitude(dolphin.memory, sample.actor)
                if conveyors:
                    row["sweet_conveyors"] = read_sweet_conveyors(dolphin.memory, conveyors)
                    row["sweet_conveyor_support_cm"] = (
                        sweet_conveyor_support(dolphin.memory, sample.actor, conveyors)
                        if sample.grounded else None
                    )
                result["samples"].append(row)
                index += 1
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        background.prepare_worker = original_worker
        if temporary is not None:
            temporary.cleanup()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"Wrote {args.output}", len(result["samples"]), flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
