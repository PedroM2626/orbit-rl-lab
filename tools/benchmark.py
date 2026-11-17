"""Run native benchmarks sequentially; write raw measurements and medians."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import platform
import statistics
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", default=["levels/tick_tock_clock.json", "levels/center_of_the_universe.json"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/latest.json"))
    args = parser.parse_args()
    if min([args.envs, args.steps, args.repeats, *args.threads]) < 1:
        parser.error("all counts must be positive")
    root = Path(__file__).resolve().parents[1]
    binary = root / "target" / "release" / ("mario-rl.exe" if os.name == "nt" else "mario-rl")
    measurements, summaries = [], []
    for level in args.levels:
        for threads in args.threads:
            group = []
            for repeat in range(args.repeats):
                environment = dict(os.environ, RAYON_NUM_THREADS=str(threads))
                result = subprocess.run([
                    str(binary), "bench", level, "--envs", str(args.envs),
                    "--steps", str(args.steps), "--seed", "1", "--json",
                ], cwd=root, env=environment, capture_output=True, text=True, check=True)
                record = json.loads(result.stdout)
                record["repeat"] = repeat
                measurements.append(record)
                group.append(record["transitions_per_second"])
            summary = {"level": level, "threads": threads, "num_envs": args.envs,
                       "median_transitions_per_second": statistics.median(group),
                       "min_transitions_per_second": min(group), "max_transitions_per_second": max(group)}
            summaries.append(summary)
            print(f"{level} | {threads} threads | {statistics.median(group):,.0f} transitions/s", flush=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"system": platform.system(), "release": platform.release(),
                 "machine": platform.machine(), "processor": platform.processor(), "logical_cpus": os.cpu_count()},
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "command": vars(args) | {"output": str(args.output)},
        "summaries": summaries, "measurements": measurements,
        "scope": "native CPU simulation + 64-feature observations + episode resets; no rendering or policy; sequential processes",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
