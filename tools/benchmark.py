"""Run a selected release CLI sequentially and preserve measurement provenance."""

from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

from benchmark_metadata import digest, machine_report, provenance


def select_binary(root, binary=None, *, allow_stale=False):
    root = Path(root)
    binary = (
        Path(binary)
        if binary
        else root
        / "target/release"
        / ("mario-rl.exe" if os.name == "nt" else "mario-rl")
    ).resolve()
    if not binary.is_file():
        raise FileNotFoundError(
            "Build the release CLI or pass --binary PATH_TO_BUILD_CACHE/mario-rl.exe"
        )
    sources = [root / name for name in ("Cargo.toml", "Cargo.lock", "build.rs")]
    sources += list((root / "src").rglob("*.rs"))
    stale = any(
        p.is_file() and p.stat().st_mtime_ns > binary.stat().st_mtime_ns
        for p in sources
    )
    if stale and not allow_stale:
        raise ValueError(
            "Rust sources are newer than this CLI. Rebuild or select the current executable with --binary; --allow-stale explicitly records an older build."
        )
    return binary, stale


def validate_measurement(record, envs, steps, threads):
    required = {
        "num_envs": envs,
        "batch_steps": steps,
        "threads": threads,
        "transitions": envs * steps,
        "build": "release",
        "includes_observations": True,
        "includes_resets": True,
        "rendering": False,
    }
    if any(record.get(key) != value for key, value in required.items()):
        raise ValueError("CLI report does not match the requested release workload")
    for key in ("seconds", "transitions_per_second", "reward_checksum"):
        if not isinstance(record.get(key), (int, float)) or not math.isfinite(
            record[key]
        ):
            raise ValueError("CLI report contains a nonfinite measurement")
    if record["seconds"] <= 0 or not math.isclose(
        record["transitions_per_second"], envs * steps / record["seconds"], rel_tol=1e-9
    ):
        raise ValueError("CLI rate and measured work disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["levels/tick_tock_clock.json", "levels/center_of_the_universe.json"],
    )
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", default="")
    parser.add_argument(
        "--binary", type=Path, help="Explicit CLI, including an isolated build cache"
    )
    parser.add_argument("--allow-stale", action="store_true")
    parser.add_argument(
        "--low-priority",
        action="store_true",
        help="Below-normal child priority on Windows",
    )
    parser.add_argument(
        "--context", default="Uncontrolled background workload; no isolation claimed"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: a fresh timestamped report under runs/benchmarks",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min([args.envs, args.steps, args.repeats, *args.threads]) < 1 or args.seed < 0:
        parser.error("counts must be positive and seed nonnegative")
    root = Path(__file__).resolve().parents[1]
    binary, stale = select_binary(root, args.binary, allow_stale=args.allow_stale)
    output = (
        args.output
        or root
        / "runs/benchmarks"
        / (
            "native-"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + ".json"
        )
    ).resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError("Use a fresh output path or explicitly pass --overwrite")
    identity, host = provenance(root), machine_report()
    measurements, summaries = [], []
    for filename in args.levels:
        level = Path(filename)
        if not level.is_absolute():
            level = root / level
        document = json.loads(level.read_text(encoding="utf-8-sig"))
        source_hash = digest(level)
        semantic_hash = hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for threads in args.threads:
            group = []
            for repeat in range(args.repeats):
                environment = dict(os.environ, RAYON_NUM_THREADS=str(threads))
                command = [
                    str(binary),
                    "bench",
                    str(level),
                    "--envs",
                    str(args.envs),
                    "--steps",
                    str(args.steps),
                    "--seed",
                    str(args.seed),
                    "--json",
                ]
                if args.variant:
                    command += ["--variant", args.variant]
                flags = 0
                if os.name == "nt":
                    flags = subprocess.CREATE_NO_WINDOW | (
                        subprocess.BELOW_NORMAL_PRIORITY_CLASS
                        if args.low_priority
                        else 0
                    )
                result = subprocess.run(
                    command,
                    cwd=root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=True,
                    creationflags=flags,
                )
                record = json.loads(result.stdout)
                validate_measurement(record, args.envs, args.steps, threads)
                record.update(
                    repeat=repeat,
                    level_file=(
                        level.relative_to(root).as_posix()
                        if level.is_relative_to(root)
                        else str(level)
                    ),
                    level_sha256=source_hash,
                    level_semantic_sha256=semantic_hash,
                )
                measurements.append(record)
                group.append(record["transitions_per_second"])
            summaries.append(
                {
                    "level": filename,
                    "variant": record["variant"],
                    "threads": threads,
                    "num_envs": args.envs,
                    "median_transitions_per_second": statistics.median(group),
                    "min_transitions_per_second": min(group),
                    "max_transitions_per_second": max(group),
                }
            )
            print(
                f"{filename} | {threads} threads | {statistics.median(group):,.0f} transitions/s",
                flush=True,
            )
    report = {
        **identity,
        "schema_version": 2,
        "kind": "native_cli_performance_measurement",
        "host": host,
        "binary": str(binary),
        "binary_sha256": digest(binary),
        "source_newer_than_binary": stale,
        "command": {**vars(args), "binary": str(binary), "output": str(output)},
        "conditions": {
            "context": args.context,
            "low_priority_requested": args.low_priority,
            "low_priority_applied": args.low_priority and os.name == "nt",
            "warmup_vector_steps": 20,
            "processes": "sequential",
            "policy_or_rendering": False,
        },
        "summaries": summaries,
        "measurements": measurements,
        "scope": "Native CPU simulation + 64-value observations + resets. Short random trajectories, not a full-course or neural-policy workload.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
