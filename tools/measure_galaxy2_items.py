"""Read Cloud and Yoshi actor states in verified SB4E01 Twisty Trials replays."""

import argparse
from contextlib import nullcontext
import csv
import json
import math
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from measure_galaxy_lava import digest

VTABLES = {
    "cloud": {"cloud": 0x806AE140, "flower": 0x806AE2E0},
    "yoshi": {"yoshi": 0x806EA4C8, "egg": 0x806EAC80, "cage": 0x8069EFB0, "tongue": 0x806EB1D8},
}
NERVES = {0x807D4450: "mini_wait", 0x807D4454: "transform", 0x807D4458: "wait",
          0x807D445C: "disperse", 0x807D4460: "disappear", 0x807D4468: "appear_first",
          0x807D446C: "appear", 0x807D4470: "item_wait", 0x807D4474: "item_get"}


def read(backend):
    row = backend.memory.sample()
    return {"scene_frame": row.scene_frame, "position": row.position, "grounded": row.grounded,
            "dead": row.dead, "health": row.health}


def verify(backend, positions, index):
    row = read(backend)
    ref = positions[index]
    if math.dist(row["position"], [float(ref[k]) for k in "xyz"]) > 0.1:
        raise RuntimeError(f"Dolphin replay diverged at sample {index}: {row}")
    return row


def locate(memory, kind, target, *, include_tongue=False):
    regions = [(0x80000000, 0x1800000)]
    if memory.reader.mem2 is not None:
        regions.append((0x90000000, 0x4000000))
    actors = {}
    for base, size in regions:
        ram = memory.reader.read_bytes(base, size)
        for name, vtable in VTABLES[kind].items():
            if name == "tongue" and not include_tongue:
                continue
            token = struct.pack(">I", vtable)
            offset = ram.find(token)
            while offset != -1:
                if offset % 4 == 0 and offset + 0x79 < len(ram):
                    position = struct.unpack_from(">3f", ram, offset + 0x14)
                    scale = struct.unpack_from(">3f", ram, offset + 0x2C)
                    spine, = struct.unpack_from(">I", ram, offset + 0x58)
                    valid_spine = any(start <= spine <= start + count - 16 for start, count in regions)
                    if (all(0 <= x <= 20 for x in scale) and all(abs(x) < 1e6 for x in position)
                            and (valid_spine or name == "tongue" and spine == 0)):
                        if name in ("cloud", "yoshi", "tongue") or math.dist(position, target) < 6000:
                            actors[(name, base + offset)] = spine
                offset = ram.find(token, offset + 1)
    return actors


def actor_sensors(memory, actor):
    """SB4E01 HitSensorKeeper entries, checked against the sensor owner."""
    # initHitSensor__9LiveActorFl stores the keeper at +0x5c in SB4E01.
    if memory.u32(actor + 0x5C) == 0:
        return []
    keeper = memory.pointer(actor + 0x5C)
    count = memory.u32(keeper + 4)
    if count > 16:
        raise RuntimeError(f"Unexpected HitSensorKeeper count {count} for actor 0x{actor:x}")
    if not count:
        return []
    entries = memory.pointer(keeper + 8)
    result = []
    for index in range(count):
        info = memory.pointer(entries + 4 * index)
        sensor = memory.pointer(info + 8)
        if memory.u32(sensor + 0x24) != actor:
            raise RuntimeError(f"HitSensor owner does not match actor 0x{actor:x}")
        x, y, z, radius = struct.unpack(">4f", memory.reader.read_bytes(sensor + 4, 16))
        enabled = memory.reader.read_bytes(sensor + 0x20, 2)
        if any(flag not in (0, 1) for flag in enabled) or not all(math.isfinite(v) for v in (x, y, z, radius)):
            raise RuntimeError(f"Unexpected HitSensor values for actor 0x{actor:x}")
        result.append({"index": index, "type": memory.u32(sensor), "center": [x, y, z], "radius": radius,
                       "system_enabled": bool(enabled[0]), "host_enabled": bool(enabled[1])})
    return result


def telemetry(backend, actors, *, sensors=False):
    memory = backend.memory
    result = read(backend)
    result["actors"] = {}
    for (label, address), spine in actors.items():
        raw = memory.reader.read_bytes(address, 0x79)
        nerve = memory.nerve(spine) if spine else None
        row = {
            "position": struct.unpack_from(">3f", raw, 0x14),
            "scale": struct.unpack_from(">3f", raw, 0x2C),
            "dead": bool(raw[0x70]), "clipped": bool(raw[0x77]),
            "nerve": NERVES.get(nerve, f"0x{nerve:x}") if nerve is not None else None,
            "step": memory.u32(spine + 12) if spine else None,
        }
        if sensors and label in ("flower", "tongue"):
            row["sensors"] = actor_sensors(memory, address)
        result["actors"][f"{label}@{address:x}"] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cloud", "yoshi"))
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-bank", type=Path)
    parser.add_argument("--start-state", type=Path)
    parser.add_argument("--mounted", action="store_true", help="Measure the mounted Yoshi jump branches")
    parser.add_argument("--tongue", action="store_true", help="Measure the mounted B-button branches")
    parser.add_argument("--sensors", action="store_true", help="Record the flower or tongue collision sensors")
    parser.add_argument("--branch", help="Capture only the named input continuation")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    if (args.mounted or args.tongue) and args.kind != "yoshi":
        parser.error("The mounted branches require Yoshi")
    harness, demo, kind = args.harness.resolve(), args.demo, args.kind
    sys.path.insert(0, str(harness / "src"))
    from smg_rl import background
    from smg_rl.config import load_config
    from smg_rl.memory import MemoryFault
    from smg_rl.native import NativeDolphin

    original_worker = background.prepare_worker

    def prepare_tongue_worker(*worker_args, **options):
        root = original_worker(*worker_args, **options)
        bindings = root / "Config/WiimoteNew.ini"
        config = bindings.read_text(encoding="utf-8")
        right = "Nunchuk/Stick/Right = `Left X+`"
        if config.count(right) != 1 or config.count(" = R1\n") != 3:
            raise RuntimeError("Expected the native Dolphin bridge's Nunchuk and shake bindings")
        config = config.replace(right, f"{right} & !R1").replace(" = R1\n", " = R1 & !`Left X+`\n")
        bindings.write_text(config + "Buttons/B = R1 & `Left X+`\nIR/Auto-Hide = False\n", encoding="utf-8")
        return root

    config = load_config(harness / "config/human-route-smg2-double-time-candidate.yaml")
    config["parallel"].update(frame_skip=1, hidden=True, quiet_ui=True, startup_timeout=45,
                              timeout=40, graphics_backend="Vulkan", native_capture="cpu")
    if kind == "cloud":
        state = args.start_state or harness / "data/SB4E01.s01"
        first, pivot = 0, 509
        target = (1350, -1000, -9950)
        programs = {
            "follow": [(10, ("w", "a")), (200, ())],
            "spin_in_air": [(1, ("spin",)), (900, ())],
            "repeat_spins": [(1, ("spin",)), (80, ("jump",)), (1, ("jump", "spin")), (240, ())],
            "flower_return_at_pickup": [(360, ())],
            "jump_from_cloud": [(1, ("spin",)), (150, ()), (80, ("jump",)), (80, ())],
            "tap_from_cloud": [(1, ("spin",)), (150, ()), (2, ("jump",)), (158, ())],
        }
    else:
        if args.anchor_bank is None:
            parser.error("Double Time needs the verified anchor bank")
        bank_path = args.anchor_bank
        bank = json.loads((bank_path / "bank.json").read_text(encoding="utf-8"))
        entry = next(e for e in bank["entries"] if e["file"] == "human-anchor-066.state" and e["accepted"])
        state = bank_path / entry["file"]
        first, pivot = entry["human_sample"], 817
        target = (-200, -1250, -16750)
        break_cage = [(25, ("a",)), (1, ("spin",)), (45, ())]
        programs = {
            f"hatch_{n}": break_cage + [(n, ("s",)), (1, ("spin",)), (70, ()), (100, ("jump",))]
            for n in (8, 14, 22)
        }
        programs["jump_into_egg"] = break_cage + [(12, ("s",)), (24, ("s", "jump")), (80, ())]

    manifest_path = demo / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trajectory_path = demo / "trajectory.csv"
    inputs_path = demo / "inputs.jsonl"
    for path in (trajectory_path, inputs_path):
        if digest(path) != manifest["files_sha256"][path.name]:
            raise RuntimeError(f"Recording hash mismatch: {path.name}")
    if first == 0:
        if digest(state) != manifest["source_state_sha256"]:
            raise RuntimeError("Slot hash differs from the recorded starting state")
    elif (digest(state) != entry["sha256"] or digest(manifest_path) != bank["source_manifest_sha256"]
          or digest(Path(config["paths"]["dolphin"])) != bank["emulator_sha256"]):
        raise RuntimeError("Anchor or emulator hash differs from the demonstrated run")
    with trajectory_path.open(newline="", encoding="utf-8") as stream:
        positions = list(csv.DictReader(stream))
    inputs = [json.loads(row) for row in inputs_path.read_text(encoding="utf-8").splitlines()]

    result = {"kind": kind, "state_sha256": digest(state), "manifest_sha256": digest(manifest_path),
              "dolphin_sha256": digest(Path(config["paths"]["dolphin"])),
              "sample": pivot, "target_position": target, "hz": 60, "branches": {}}
    input_profile = patch.object(background, "prepare_worker", prepare_tongue_worker) if args.tongue else nullcontext()
    with input_profile, TemporaryDirectory(prefix=f"orbit-galaxy2-{kind}-", ignore_cleanup_errors=True) as folder:
        config["paths"]["user"] = str(Path(folder) / "template")
        backend = NativeDolphin(config)
        try:
            backend.load_state(state)
            verify(backend, positions, first)
            for i in range(first, pivot):
                item = inputs[i]
                if item["sample"] != i or item["duration_frames"] != 2:
                    raise RuntimeError("Expected two Wii frames per recorded control")
                for _ in range(2):
                    backend.advance(tuple(item["controls"]))
            verify(backend, positions, pivot)
            if args.sensors and not actor_sensors(backend.memory, backend.memory.sample().actor):
                raise RuntimeError("Could not validate the SB4E01 sensor layout on Mario")
            actors = locate(backend.memory, kind, target)
            if not actors:
                raise RuntimeError("No actor matched live SB4E01 layout")
            before = telemetry(backend, actors, sensors=args.sensors)
            if args.mounted or args.tongue:
                for frames, keys in programs["jump_into_egg"]:
                    for _ in range(frames):
                        backend.advance(keys)
                if args.tongue:
                    actors = locate(backend.memory, kind, target, include_tongue=True)
                before = telemetry(backend, actors, sensors=args.sensors)
                if not any(k.startswith("yoshi@") and not actor["dead"]
                           and math.dist(actor["position"], before["position"]) < 2.0
                           for k, actor in before["actors"].items()):
                    raise RuntimeError("The verified input prefix did not mount Yoshi")
                programs = {
                    "tap": [(1, ("jump",)), (130, ())],
                    "hold": [(110, ("jump",)), (60, ())],
                    "repress": [(1, ("jump",)), (17, ()), (90, ("jump",)), (60, ())],
                    "dismount": [(1, ("crouch", "jump")), (130, ())],
                }
                if args.tongue:
                    b = ("d", "spin")
                    programs = {
                        "neutral": [(90, ())],
                        "tongue_tap": [(1, b), (89, ())],
                        "tongue_hold": [(35, b), (55, ())],
                        "tongue_repeat": [(1, b), (11, ()), (1, b), (77, ())],
                        "tongue_air": [(12, ("jump",)), (1, ("jump", *b)), (77, ())],
                        "wait_for_damage": [(480, ())],
                    }
            print("Verified starting point", before["scene_frame"], before["position"],
                  len(before["actors"]), "actors", flush=True)
            if args.branch is not None:
                if args.branch not in programs:
                    parser.error(f"Unknown continuation {args.branch!r}")
                programs = {args.branch: programs[args.branch]}
            marker = Path(folder) / "probe-point.state"
            backend.save_state(marker)
            for label, phases in programs.items():
                backend.load_state(marker)
                if telemetry(backend, actors, sensors=args.sensors) != before:
                    raise RuntimeError("Restored start does not match the verified state")
                rows = [before]
                try:
                    for frames, keys in phases:
                        for _ in range(frames):
                            backend.advance(keys)
                            rows.append({**telemetry(backend, actors, sensors=args.sensors), "keys": keys})
                except MemoryFault as exc:
                    result.setdefault("telemetry_stops", {})[label] = str(exc)
                result["branches"][label] = rows
                print(label, "closest", min(math.dist(row["position"], target) for row in rows),
                      "through", rows[-1]["scene_frame"], "position", rows[-1]["position"], flush=True)
        finally:
            backend.close()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
