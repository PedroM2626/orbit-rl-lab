"""Evaluate a single recorded controller with bounded startup waits on fresh seeds."""

import argparse
import json
from pathlib import Path

from verify_replay_corpus import native_build_target, replay_recording
from verify_sequences import digest
from mario_rl.env import _find_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--delays", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.seeds, *args.delays) < 0:
        parser.error("Seeds and delays must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.delays)) != len(args.delays):
        parser.error("Use distinct seeds and delays")
    if args.output.exists():
        parser.error("Select a fresh output path")
    library = _find_library(args.library)
    target = native_build_target(library)
    rows = []
    report = {
        "native_target": target,
        "native_sha256": digest(library),
        "sequence_sha256": digest(args.sequence),
        "tested_delays": args.delays,
        "results": rows,
    }
    for seed in args.seeds:
        attempts = []
        for delay in args.delays:
            result = replay_recording(
                args.sequence,
                library=library,
                target=target,
                episodes=1,
                seed=seed,
                start_delay=delay,
            )
            attempts.append({
                "delay": delay,
                "trace": result["trace"],
                "adjusted_controls": result["adjusted_controls"],
                **result["results"][0],
            })
            if result["accepted_episodes"]:
                break
        chosen_delay = attempts[-1]["delay"] if not attempts[-1]["errors"] else None
        rows.append({"seed": seed, "accepted_delay": chosen_delay, "attempts": attempts})
        print(seed, chosen_delay, flush=True)
    report["accepted_seeds"] = sum(row["accepted_delay"] is not None for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    return int(report["accepted_seeds"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
