"""Time complete native replay batches, including the Python replay driver."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmark_metadata import machine_report
from verify_replay_corpus import native_build_target, recording, replay_recording
from verify_sequences import ROOT, digest
from mario_rl.env import _find_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.episodes, args.repeats) < 1 or args.seed < 0:
        parser.error("Use positive counts and a nonnegative seed")
    if args.output.exists():
        parser.error("Select a fresh output path")
    library = _find_library(args.library)
    target = native_build_target(library)
    level = ROOT / recording(args.sequence)["level"]
    report = {
        "context": args.context,
        "machine_before": machine_report(),
        "native_target": target,
        "native_sha256": digest(library),
        "level_sha256": digest(level),
        "sequence_sha256": digest(args.sequence),
        "samples": [],
    }
    for _ in range(args.repeats):
        started = perf_counter()
        replay = replay_recording(
            args.sequence, library=library, target=target, episodes=args.episodes, seed=args.seed
        )
        seconds = perf_counter() - started
        steps = sum(row["steps"] for row in replay["results"])
        report["samples"].append({"seconds": seconds, "native_steps": steps, **replay})
    report["machine_after"] = machine_report()
    trace = report["samples"][0]["trace"]
    report["trace_sha256"] = digest(args.sequence.with_name(trace)) if trace else None
    complete = all(row["accepted_episodes"] == args.episodes for row in report["samples"])
    report["complete"] = complete
    if complete:
        report["median_completed_steps_per_second"] = median(
            row["native_steps"] / row["seconds"] for row in report["samples"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    return int(not complete)


if __name__ == "__main__":
    raise SystemExit(main())
