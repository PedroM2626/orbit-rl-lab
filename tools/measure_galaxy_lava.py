"""Read Center's four lava hazards during a replay of the local two-frame demonstration."""

import argparse
import csv
import hashlib
import json
import math
import struct
import sys
from bisect import bisect_right
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from import_galaxy import GalaxyImporter

LAVA_VTABLE_USA = 0x805835B0
WAIT_USA = 0x806A09C4
EXIT_USA = 0x806A09DC


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(memory, hazards):
    """Match live actors by wait, speed, offset and both rail endpoints."""
    found = {actor["id"]: [] for actor in hazards}
    ranges = [(0x80000000, 0x1800000)]
    if memory.reader.mem2 is not None:
        ranges.append((0x90000000, 0x4000000))
    for base, size in ranges:
        ram = memory.reader.read_bytes(base, size)
        for actor in hazards:
            spec = actor["lava_prominence"]
            signature = struct.pack(">if", spec["wait_frames"], spec["speed"])
            offset = ram.find(signature)
            while offset != -1:
                start = offset - 0x8C
                if start >= 0 and start % 4 == 0 and start + 0xCC <= size:
                    ends = struct.unpack_from(">6f", ram, start + 0xB4)
                    expected = [value / spec["unit_scale"] for p in (spec["path"][0], spec["path"][-1]) for value in p]
                    exit_offset, = struct.unpack_from(">f", ram, start + 0x98)
                    if exit_offset == spec["end_offset"] and all(abs(a - b) < 4 for a, b in zip(ends, expected)):
                        found[actor["id"]].append(base + start)
                offset = ram.find(signature, offset + 1)
    if any(len(addresses) != 1 for addresses in found.values()):
        raise RuntimeError(f"Could not uniquely identify each live actor: {found}")
    actors = {name: addresses[0] for name, addresses in found.items()}
    if len(set(actors.values())) != len(hazards) or any(memory.pointer(a) != LAVA_VTABLE_USA for a in actors.values()):
        raise RuntimeError("The matched hazards do not have distinct USA LavaProminence objects")
    return actors


def body_sensor(memory, actor):
    keeper = memory.pointer(actor + 0x54)
    if memory.u32(keeper + 4) != 1:
        raise RuntimeError("Expected a single LavaProminence sensor")
    info = memory.pointer(memory.pointer(keeper + 8))
    sensor = memory.pointer(info + 8)
    radius, = struct.unpack(">f", memory.reader.read_bytes(sensor + 0x10, 4))
    if memory.pointer(sensor + 0x24) != actor or radius != 120:
        raise RuntimeError("The LavaProminence sensor has an unexpected host or radius")
    return sensor


def sample(memory, actor, sensor):
    raw = memory.reader.read_bytes(actor, 0xCC)
    spine = memory.pointer(actor + 0x50)
    marker = memory.reader.read_bytes(sensor + 4, 0x1E)
    return {
        "position": struct.unpack_from(">3f", raw, 0x0C),
        "coordinate": struct.unpack_from(">f", raw, 0x94)[0],
        "nerve": memory.nerve(spine), "step": memory.u32(spine + 12),
        "clipped": bool(raw[0x6F]), "hidden": bool(raw[0x6C]),
        "sensor_position": struct.unpack_from(">3f", marker),
        "sensor_active": bool(marker[0x1C] and marker[0x1D]),
    }


def sample_player(memory, frame):
    telemetry = memory.sample()
    mario = memory.pointer(telemetry.actor + memory.profile.mario_offset)
    current_state = memory.u32(mario + 0x97C)
    status = memory.u32(memory.pointer(mario + 0x97C) + 0x0C) if current_state else 0
    if not 0 <= status <= 0x23:
        raise RuntimeError("Unrecognized USA Mario controller status")
    return {"frame": frame, "health": telemetry.health, "position": telemetry.position,
            "grounded": telemetry.grounded, "status": status}


def summarize(result, hazards):
    """Compare live travel against both imported routes and record clipping transitions."""
    report = {key: value for key, value in result.items() if key not in ("actors", "player_samples")}
    report["actors"] = {}
    for hazard in hazards:
        name = hazard["id"]
        spec = hazard["lava_prominence"]
        rows = result["actors"][name]["samples"]
        scale = spec["unit_scale"]
        path = spec["path"]
        lengths = [0.0]
        for a, b in pairwise(path):
            lengths.append(lengths[-1] + math.dist(a, b))
        source_errors, polyline_errors, exits, clipping_entries = [], [], [], []
        frame_count = len(spec["rail_frames"])
        checkpoint_frames = {1, frame_count // 2, frame_count}
        checkpoints = {}
        for prior, row in pairwise(rows):
            if not prior["clipped"] and row["clipped"]:
                clipping_entries.append({"frame": row["frame"], "coordinate": row["coordinate"],
                                         "reset_to_wait": row["nerve"] == WAIT_USA and row["step"] == 0xFFFFFFFF,
                                         "sensor_active": row["sensor_active"]})
            coordinate = row["coordinate"]
            if row["clipped"] or coordinate <= prior["coordinate"]:
                continue
            frame = round(coordinate / spec["speed"])
            if not 0 < frame <= frame_count:
                raise ValueError(f"{name} advanced outside the imported rail table on frame {row['frame']}")
            if row["nerve"] == EXIT_USA:
                exits.append(frame)
            position = [value * scale for value in row["position"]]
            if frame in checkpoint_frames:
                checkpoints.setdefault(frame, position)
            source_errors.append(math.dist(position, spec["rail_frames"][frame - 1]))
            distance = min(coordinate * scale, lengths[-1])
            edge = min(bisect_right(lengths, distance) - 1, len(path) - 2)
            fraction = (distance - lengths[edge]) / (lengths[edge + 1] - lengths[edge])
            point = [a + fraction * (b - a) for a, b in zip(path[edge], path[edge + 1])]
            polyline_errors.append(math.dist(position, point))
        if not source_errors or not exits:
            raise ValueError(f"The capture has no complete on-rail cycle for {name}")
        report["actors"][name] = {"wait": spec["wait_frames"], "compared_frames": len(source_errors),
                                  "source_frames_per_ride": frame_count, "live_frames_per_ride": exits,
                                  "rail_checkpoints_m": [{"rail_frame": frame, "position": checkpoints[frame]}
                                                         for frame in sorted(checkpoints)],
                                  "source_error_m": {"median": median(source_errors), "max": max(source_errors)},
                                  "polyline_error_m": {"median": median(polyline_errors), "max": max(polyline_errors)},
                                  "active_sensor_max_error_m": scale * max(
                                      (math.dist(row["position"], row["sensor_position"]) for row in rows if row["sensor_active"]),
                                      default=0.0),
                                  "hidden_with_active_sensor_frames": sum(r["hidden"] and r["sensor_active"] for r in rows),
                                  "clipped_with_active_sensor_frames": sum(r["clipped"] and r["sensor_active"] for r in rows),
                                  "clipping_entries": clipping_entries}
    if "player_samples" in result:
        player = result["player_samples"]
        report["player_damage_events"] = []
        for index, (prior, row) in enumerate(pairwise(player), 1):
            if row["health"] >= prior["health"]:
                continue
            nearby = [(math.dist(row["position"], sample["sensor_position"]), name)
                      for name, actor in result["actors"].items()
                      if (sample := actor["samples"][index])["sensor_active"]]
            end = next((i for i in range(index + 1, len(player)) if player[i]["status"] == prior["status"]), len(player))
            event = {"frame": row["frame"], "health_before": prior["health"], "health_after": row["health"],
                     "status_before": prior["status"], "status_after": row["status"],
                     "returned_to_previous_status": end < len(player),
                     "status_runs": [{"status": status, "frames": sum(1 for _ in run)}
                                     for status, run in groupby(player[index:end], key=lambda p: p["status"])]}
            if nearby:
                distance, name = min(nearby)
                event.update(nearest_active_lava=name, player_origin_sensor_distance_units=distance)
            report["player_damage_events"].append(event)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path, help="Local Galaxy 1 extraction")
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--anchor-bank", required=True, type=Path)
    parser.add_argument("--anchor", default="human-anchor-021.state")
    parser.add_argument("--stop-sample", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary-output", type=Path, help="Also write the comparison report once all four rides are observed")
    args = parser.parse_args()
    if args.output.exists() or (args.summary_output is not None and
                                (args.summary_output.exists() or args.summary_output.resolve() == args.output.resolve())):
        parser.error("Select a fresh output path")
    sys.path.insert(0, str(args.harness.resolve() / "src"))
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config = load_config(args.harness.resolve() / "config/smg1-center-validation.yaml")
    bank = json.loads((args.anchor_bank / "bank.json").read_text(encoding="utf-8"))
    anchor = next((e for e in bank["entries"] if e["file"] == args.anchor and e["accepted"]), None)
    if anchor is None:
        parser.error("Choose an accepted state in the anchor bank")
    first = anchor["human_sample"]
    anchor_path = args.anchor_bank / args.anchor
    manifest_path = args.demo / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs_path = args.demo / "inputs.jsonl"
    trajectory_path = args.demo / "trajectory.csv"
    inputs = [json.loads(line) for line in inputs_path.read_text(encoding="utf-8").splitlines()]
    if (digest(manifest_path) != bank["source_manifest_sha256"] or digest(anchor_path) != anchor["sha256"]
            or digest(inputs_path) != manifest["files_sha256"]["inputs.jsonl"]
            or digest(trajectory_path) != manifest["files_sha256"]["trajectory.csv"]
            or digest(Path(config["paths"]["dolphin"])) != bank["emulator_sha256"]
            or not first < args.stop_sample <= len(inputs)):
        raise ValueError("The anchor, emulator, input timeline or sample range differs from the verified calibration")
    with trajectory_path.open(encoding="utf-8", newline="") as stream:
        expected = list(csv.DictReader(stream))[args.stop_sample]

    level = GalaxyImporter(args.root, "KoopaBattleVs3Galaxy", source_lava_rail=True).build()
    hazards = [h for h in level["hazards"] if h["kind"] == "lava_prominence"]
    result = {"scope": "Read-only actor telemetry during a saved human route prefix",
              "anchor": args.anchor, "anchor_sha256": anchor["sha256"],
              "demo_sha256": bank["source_manifest_sha256"], "dolphin_sha256": bank["emulator_sha256"],
              "start_sample": first, "stop_sample": args.stop_sample, "hz": 60, "actors": {}, "player_samples": []}
    with TemporaryDirectory(prefix="orbit-galaxy-lava-", ignore_cleanup_errors=True) as folder:
        config["paths"]["user"] = str(Path(folder) / "template")
        config["parallel"].update(frame_skip=1, hidden=True, quiet_ui=True, startup_timeout=35)
        backend = NativeDolphin(config)
        try:
            backend.load_state(anchor_path)
            initial = backend.memory.sample()
            if initial.scene_frame != anchor["scene_frame"] or math.dist(initial.position, anchor["position"]) > 0.1:
                raise RuntimeError("The loaded emulator state differs from the verified anchor")
            if not hasattr(backend.memory.reader, "mem2"):
                raise RuntimeError("The capture requires the PID-scoped emulator memory reader")
            actors = locate(backend.memory, hazards)
            sensors = {key: body_sensor(backend.memory, actor) for key, actor in actors.items()}
            result["actors"] = {h["id"]: {"wait": h["lava_prominence"]["wait_frames"], "samples": []} for h in hazards}
            for i in range(first, args.stop_sample):
                item = inputs[i]
                if item["sample"] != i or item["duration_frames"] != 2:
                    raise ValueError("Expected the verified two-frame input timeline")
                for frame in range(2):
                    backend.advance(tuple(item["controls"]))
                    source_frame = 2 * i + frame + 1
                    for name, actor in actors.items():
                        row = sample(backend.memory, actor, sensors[name])
                        row["frame"] = source_frame
                        result["actors"][name]["samples"].append(row)
                    result["player_samples"].append(sample_player(backend.memory, source_frame))
                if i % 300 == 0:
                    print(f"Recorded through demonstration sample {i}", flush=True)
            result["final_player_position"] = backend.memory.sample().position
            result["final_player_error_units"] = math.dist(result["final_player_position"],
                                                          [float(expected[axis]) for axis in "xyz"])
            if result["final_player_error_units"] > 0.1:
                raise RuntimeError("The measured player endpoint diverged from the verified demonstration")
        finally:
            backend.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    if args.summary_output is not None:
        report = summarize(result, hazards)
        report["capture_sha256"] = digest(args.output)
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
