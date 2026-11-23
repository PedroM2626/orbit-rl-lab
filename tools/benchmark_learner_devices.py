"""Finite end-to-end CPU/CUDA learner workloads, with immutable source copies.

This measures actual collection, inference, replay/rollouts, optimization and
checkpointing. A single loaded-machine sample cannot establish hardware speedup
or learned course completion. Existing training processes are never controlled.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl.env import _find_library
from benchmark_metadata import lower_own_priority, machine_report


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finalize(report, output, devices):
    expected = {
        (algorithm, device) for algorithm in ("ppo", "btr") for device in devices
    }
    actual = [(row["algorithm"], row["device"]) for row in report["results"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Not all requested device workloads completed")
    archive = Path(report["source_archive"])
    if digest(archive) != report["source_archive_sha256"]:
        raise ValueError("Source archive changed")
    with zipfile.ZipFile(archive) as z:
        if any(
            hashlib.sha256(z.read(name)).hexdigest() != value
            for name, value in report["source_hashes"].items()
        ):
            raise ValueError("Frozen source hashes do not match")
    for row in report["results"]:
        directory = output / f"{row['algorithm']}-{row['device']}"
        summary = json.loads((directory / "training_summary.json").read_text())
        manifest = json.loads((directory / "manifest.json").read_text())
        if (
            summary != row["summary"]
            or manifest != row["manifest"]
            or summary["transitions"] != report["transitions_per_run"]
        ):
            raise ValueError(
                "Completed workload records changed or missed their budget"
            )
        if (
            digest(directory / "checkpoint.pt")
            != summary["evaluation"]["checkpoint_sha256"]
        ):
            raise ValueError("Evaluated checkpoint changed")
        if manifest["native_library_sha256"] != report["native_sha256"]:
            raise ValueError("Native builds differ")
    for algorithm in ("ppo", "btr"):
        signatures = {
            json.dumps(row["manifest"]["task_signature"], sort_keys=True)
            for row in report["results"]
            if row["algorithm"] == algorithm
        }
        if len(signatures) != 1:
            raise ValueError("Device runs did not use the same task")
    report["complete"] = True
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    report["machine_after"] = machine_report()
    (output / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=65536)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--obs",
        choices=("vector", "features", "avatar", "lidar", "pixels"),
        default="lidar",
    )
    parser.add_argument(
        "--actions",
        default="platformer54",
        choices=("compact21", "platformer54", "sunshine33", "sunshine66"),
    )
    parser.add_argument(
        "--devices", nargs="+", default=["cpu", "cuda"], choices=("cpu", "cuda")
    )
    parser.add_argument("--rayon-threads", type=int, default=4)
    parser.add_argument("--context", required=True)
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Validate and finalize existing completed progress; does not rerun training",
    )
    args = parser.parse_args()
    if (
        min(args.transitions, args.num_envs, args.rayon_threads) < 1
        or args.transitions % args.num_envs
        or args.seed < 0
    ):
        parser.error("Use positive/divisible counts and a nonnegative seed")
    if len(set(args.devices)) != len(args.devices):
        parser.error("Use distinct devices")
    if args.finalize:
        output = args.output.resolve()
        if (output / "comparison.json").exists():
            raise FileExistsError("A finalized report already exists")
        report = json.loads((output / "progress.json").read_text())
        report["postprocessing_recovery"] = (
            "Validated completed per-run records and frozen source archive without rerunning training."
        )
        finalize(report, output, args.devices)
        return
    import torch

    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; omit it explicitly for a CPU-only run")
    library = _find_library(args.library)
    native_hash, level_hash = digest(library), digest(args.level)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    low_priority = lower_own_priority()
    os.environ["RAYON_NUM_THREADS"] = str(args.rayon_threads)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    source = output / "source"
    sources = list((ROOT / "python/mario_rl").glob("*.py"))
    sources += [
        ROOT / name
        for name in (
            "examples/train_learner_comparison.py",
            "tools/benchmark_metadata.py",
            "tools/benchmark_learner_devices.py",
        )
    ]
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        copied = source / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copied)
        hashes[relative.as_posix()] = digest(copied)
    (source / "SOURCE_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive = output / "source.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for path in source.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(source).as_posix())
    report = {
        "kind": "finite_end_to_end_learner_device_workload",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "context": args.context,
        "machine_before": machine_report(),
        "native_sha256": native_hash,
        "input_level_sha256": level_hash,
        "source_archive": str(archive),
        "source_archive_sha256": digest(archive),
        "source_hashes": hashes,
        "rayon_threads": args.rayon_threads,
        "torch_threads": 1,
        "below_normal_priority_applied": low_priority,
        "transitions_per_run": args.transitions,
        "training_start_fraction": 1.0,
        "results": [],
        "complete": False,
        "limits": "One sequential sample per algorithm/device, on a concurrently loaded host. Trajectories can differ between CPU/CUDA even with identical task/seed. No causal hardware/algorithm ranking, convergence, original-game fidelity or transfer claim. Training-loop seconds include collection, policy inference, host/device transfers, replay/rollouts, updates, logging and checkpoint writes; process-wall seconds additionally include startup, initialization and frozen full-spawn evaluation. Rendering, when selected, uses the native CPU renderer, not the CUDA reference rasterizer.",
    }
    for index, algorithm in enumerate(("ppo", "btr")):
        for device in (
            args.devices if index % 2 == 0 else list(reversed(args.devices))
        ):
            directory = output / f"{algorithm}-{device}"
            command = [
                sys.executable,
                "-u",
                str(source / "examples/train_learner_comparison.py"),
                "--algorithm",
                algorithm,
                "--level",
                str(args.level.resolve()),
                "--variant",
                args.variant,
                "--run-dir",
                str(directory),
                "--library",
                str(library),
                "--obs",
                args.obs,
                "--actions",
                args.actions,
                "--transitions",
                str(args.transitions),
                "--num-envs",
                str(args.num_envs),
                "--seed",
                str(args.seed),
                "--device",
                device,
                "--torch-threads",
                "1",
                "--start-fraction",
                "1",
                "--learning-starts",
                "2048",
                "--log-every",
                str(args.transitions),
                "--eval-episodes",
                "16",
                "--eval-cap",
                "6000",
            ]
            print(json.dumps({"starting": algorithm, "device": device}), flush=True)
            started = time.perf_counter()
            with (output / f"{algorithm}-{device}.log").open(
                "w", encoding="utf8"
            ) as log:
                subprocess.run(
                    command,
                    cwd=source,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            elapsed = time.perf_counter() - started
            summary = json.loads((directory / "training_summary.json").read_text())
            manifest = json.loads((directory / "manifest.json").read_text())
            if digest(library) != native_hash or digest(args.level) != level_hash:
                raise RuntimeError("Frozen native or input level changed")
            report["results"].append(
                {
                    "algorithm": algorithm,
                    "device": device,
                    "command": command,
                    "process_wall_seconds": elapsed,
                    "summary": summary,
                    "manifest": manifest,
                }
            )
            (output / "progress.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(
                json.dumps(
                    {
                        "finished": algorithm,
                        "device": device,
                        "process_wall_seconds": elapsed,
                        "training_loop_seconds": summary["seconds"],
                    }
                ),
                flush=True,
            )
    finalize(report, output, args.devices)


if __name__ == "__main__":
    main()
