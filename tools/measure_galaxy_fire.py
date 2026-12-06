"""Replay the verified Galaxy 1 lava impact and vary the controls after contact."""

import argparse
import json
import math
import struct
import sys
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from measure_galaxy_lava import digest, sample_player

BEFORE = 3709
END = 3970
CONTROLS = {"recorded": None, "neutral": (), "forward": ("w",), "left": ("a",), "right": ("d",)}
CENTER_DISK_POSITION = (18714.635, 6833.360, 124798.926)
ROTATE_MOVE_OBJ_VTABLE_USA = 0x805894A4


def locate_rotating_disk(memory):
    """Find the disk's RotateMoveObj by its world position on the verified USA executable."""
    ranges = [(0x80000000, 0x1800000)]
    if memory.reader.mem2 is not None:
        ranges.append((0x90000000, 0x4000000))
    found = []
    signature = struct.pack(">I", ROTATE_MOVE_OBJ_VTABLE_USA)
    for base, size in ranges:
        ram = memory.reader.read_bytes(base, size)
        offset = ram.find(signature)
        while offset != -1:
            if offset % 4 == 0 and offset + 0xA8 <= size:
                position = struct.unpack_from(">3f", ram, offset + 0x0C)
                if math.dist(position, CENTER_DISK_POSITION) < 2:
                    actor = base + offset
                    rotator, = struct.unpack_from(">I", ram, offset + 0xA4)
                    if (any(lo <= rotator <= lo + span - 0x3C for lo, span in ranges)
                            and memory.pointer(rotator + 0x10) == actor):
                        found.append((actor, rotator))
            offset = ram.find(signature, offset + 1)
    if len(found) != 1:
        raise RuntimeError(f"Expected one live Center rotating disk, found {len(found)}")
    return found[0]


def read_rotating_disk(memory, disk):
    actor, rotator = disk
    if memory.pointer(actor + 0xA4) != rotator or memory.pointer(rotator + 0x10) != actor:
        raise RuntimeError("Center disk rotator no longer matches the sampled actor")
    raw = memory.reader.read_bytes(rotator + 0x18, 0x24)
    speed, limit = struct.unpack_from(">ff", raw)
    velocity, angle, axis = struct.unpack_from(">ffi", raw, 0x10)
    if (limit != 0 or axis != 0 or abs(speed + 0.2) > 1e-6
            or not all(math.isfinite(v) for v in (speed, velocity, angle))
            or abs(angle) > 360 or velocity not in (0.0, speed)):
        raise RuntimeError("Unexpected Center disk rotation profile")
    return {"angle_deg": angle, "velocity_deg_per_frame": velocity,
            "speed_deg_per_frame": speed, "axis": axis,
            "clipped": bool(memory.reader.read_bytes(actor + 0x6F, 1)[0])}


def read_player(memory, frame, disk=None):
    telemetry = memory.sample()
    mario = memory.pointer(telemetry.actor + memory.profile.mario_offset)
    row = sample_player(memory, frame)
    row["scene_frame"] = telemetry.scene_frame
    for name, offset in (("jump", 0x2D4), ("gravity", 0x1D8), ("front", 0x208), ("pad", 0x1CC)):
        row[name] = struct.unpack(">3f", memory.reader.read_bytes(mario + offset, 12))
    if row["status"] == 9:
        state = memory.pointer(mario + 0x97C)
        raw = memory.reader.read_bytes(state + 0x14, 0x16)
        row["dance_drift"] = struct.unpack_from(">3f", raw)
        row["dance_vertical"] = struct.unpack_from(">f", raw, 12)[0]
        row["dance_bounces"] = raw[0x14]
    elif row["status"] == 10:
        state = memory.pointer(mario + 0x97C)
        raw = memory.reader.read_bytes(state + 0x12, 4)
        row["run_timer"], row["run_phase"] = struct.unpack(">HH", raw)
    if disk is not None:
        row["rotating_disk"] = read_rotating_disk(memory, disk)
    return row


def capture(harness, demo, bank_path, reference, *, rotating_disk=False):
    sys.path.insert(0, str(harness.resolve() / "src"))
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config = load_config(harness.resolve() / "config/smg1-center-validation.yaml")
    bank = json.loads((bank_path / "bank.json").read_text(encoding="utf-8"))
    prior = json.loads(reference.read_text(encoding="utf-8"))
    anchor = next((e for e in bank["entries"] if e["file"] == prior["anchor"] and e["accepted"]), None)
    if anchor is None:
        raise ValueError("The reference capture must use an accepted anchor in the supplied bank")
    anchor_path = bank_path / anchor["file"]
    manifest_path = demo / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = digest(manifest_path)
    inputs_path = demo / "inputs.jsonl"
    inputs = [json.loads(line) for line in inputs_path.read_text(encoding="utf-8").splitlines()]
    if (config["game"]["id"] != "RMGE01"
            or manifest_hash != bank["source_manifest_sha256"] or manifest_hash != prior["demo_sha256"]
            or digest(inputs_path) != manifest["files_sha256"]["inputs.jsonl"]
            or digest(anchor_path) != anchor["sha256"] or anchor["sha256"] != prior["anchor_sha256"]
            or digest(Path(config["paths"]["dolphin"])) != bank["emulator_sha256"]
            or bank["emulator_sha256"] != prior["dolphin_sha256"]):
        raise ValueError("The emulator, anchor and demonstration must match the original lava capture")
    expected = {row["frame"]: row for row in prior["player_samples"]}

    def recorded(frame):
        index = (frame - 1) // 2
        item = inputs[index]
        if item["sample"] != index or item["duration_frames"] != 2:
            raise ValueError("Expected the verified two-frame timeline")
        return tuple(item["controls"])

    results = {}
    with TemporaryDirectory(prefix="orbit-galaxy-fire-", ignore_cleanup_errors=True) as folder:
        config["paths"]["user"] = str(Path(folder) / "template")
        config["parallel"].update(frame_skip=1, hidden=True, quiet_ui=True, startup_timeout=35)
        backend = NativeDolphin(config)
        try:
            backend.load_state(anchor_path)
            initial = backend.memory.sample()
            if initial.scene_frame != anchor["scene_frame"] or math.dist(initial.position, anchor["position"]) > 0.1:
                raise RuntimeError("The loaded emulator state differs from the verified anchor")
            for frame in range(2 * anchor["human_sample"] + 1, BEFORE + 1):
                backend.advance(recorded(frame))
            disk = locate_rotating_disk(backend.memory) if rotating_disk else None
            before = read_player(backend.memory, BEFORE, disk)
            check_reference(before, expected[BEFORE])
            stamp = Path(folder) / "before-impact.state"
            backend.save_state(stamp)
            for name, controls in CONTROLS.items():
                backend.load_state(stamp)
                if read_player(backend.memory, BEFORE, disk) != before:
                    raise RuntimeError("Restoring the pre-impact state changed the measured player")
                rows = [before]
                for frame in range(BEFORE + 1, END + 1):
                    keys = recorded(frame) if controls is None or frame == BEFORE + 1 else controls
                    backend.advance(keys)
                    rows.append({**read_player(backend.memory, frame, disk), "keys": keys})
                if rows[1]["status"] != 9 or rows[1]["health"] != before["health"] - 1:
                    raise RuntimeError(f"{name}: did not reproduce the initial strong-fire impact")
                if controls is None:
                    for row in rows:
                        check_reference(row, expected[row["frame"]])
                results[name] = rows
                print(f"Captured {name} continuation through frame {END}", flush=True)
        finally:
            backend.close()
    return results


def check_reference(row, expected):
    if (row["health"] != expected["health"] or row["status"] != expected["status"]
            or row["grounded"] != expected["grounded"]
            or math.dist(row["position"], expected["position"]) > 0.1):
        raise RuntimeError(f"The recorded path diverged from the reference at frame {row['frame']}")


def summarize(branches):
    before, hit = branches["recorded"][:2]
    delta = [b - a for a, b in zip(before["position"], hit["position"])]
    report = {
        "game": "RMGE01",
        "stage": "KoopaBattleVs3Galaxy",
        "scope": "Dolphin player telemetry from five controls after a common strong-fire hit",
        "hz": 60,
        "impact_frame": hit["frame"],
        "gravity_at_impact": hit["gravity"],
        "impact_displacement_units": delta,
        "impact_displacement_along_local_up_units": -math.fsum(a * b for a, b in zip(delta, hit["gravity"])),
        "dance_initial_vertical_state_units_per_frame": hit["dance_vertical"],
        "branches": {
            name: {
                "controls_after_impact": CONTROLS[name],
                "health_and_status_changes": [
                    {key: row[key] for key in ("frame", "health", "status")}
                    for previous, row in pairwise(rows)
                    if (previous["health"], previous["status"]) != (row["health"], row["status"])
                ],
                "safe_bounce_frames": [
                    row["frame"] for previous, row in pairwise(rows)
                    if row.get("dance_bounces") == 1 and previous.get("dance_bounces") == 0
                ],
                "sprint_starts": [
                    {"frame": row["frame"], "timer": row["run_timer"]} for previous, row in pairwise(rows)
                    if row.get("run_phase") == 1 and previous.get("run_phase") != 1
                ],
                "final_position_units": rows[-1]["position"],
            }
            for name, rows in branches.items()
        },
    }
    if "rotating_disk" in before:
        report["rotating_disk"] = {
            "initial": before["rotating_disk"],
            "branches": {
                name: {
                    "clipped_frames": sum(row["rotating_disk"]["clipped"] for row in rows),
                    "angle_deg_at_safe_bounce": [
                        {"frame": row["frame"], "angle_deg": row["rotating_disk"]["angle_deg"]}
                        for previous, row in pairwise(rows)
                        if previous.get("dance_bounces") == 0 and row.get("dance_bounces") == 1
                    ],
                }
                for name, rows in branches.items()
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("harness", "demo", "anchor-bank", "reference", "output", "summary-output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--rotating-disk", action="store_true", help="Record the live Center disk angle")
    args = parser.parse_args()
    outputs = (args.output.resolve(), args.summary_output.resolve())
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        parser.error("Select separate fresh output paths")
    branches = capture(args.harness, args.demo, args.anchor_bank, args.reference,
                       rotating_disk=args.rotating_disk)
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("x", encoding="utf-8") as stream:
        json.dump(branches, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    report = summarize(branches)
    report["capture_sha256"] = digest(outputs[0])
    report["reference_capture_sha256"] = digest(args.reference)
    outputs[1].parent.mkdir(parents=True, exist_ok=True)
    with outputs[1].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
