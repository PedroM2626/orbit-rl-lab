"""Replay DS clock tapes without feedback. Compare per-step position/velocity digests across builds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_sequences import ROOT, BatchEnv, saved_controls


def replay(path, seed, library):
    record = json.loads((ROOT / path).read_text(encoding="utf-8-sig"))
    controls = np.repeat(saved_controls(record), record["hold"], axis=0)
    with BatchEnv(
        ROOT / record["level"],
        variant=record["variant"],
        character=record.get("character"),
        seed=seed,
        library=library,
    ) as env:
        trace = []
        for action in controls:
            env.step(action[None, :])
            trace.append(env.observations[0, :6].copy())
            if env.terminated[0] or env.truncated[0]:
                break
        state = env.state()
    return dict(
        success=state["success"],
        steps=state["steps"],
        exact=state["steps"] == record["steps"],
        digest=hashlib.sha256(np.asarray(trace, dtype="<f4").tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--reports", default="ttc_ds_*_seed_plans_*.json")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    results = {}
    for report in sorted((ROOT / "benchmarks").glob(args.reports)):
        for row in json.loads(report.read_text(encoding="utf-8"))["results"]:
            path = row["sequence"]
            seed = row["results"][0]["seed"]
            key = f"{path}#{seed}"
            if key in results:
                continue
            results[key] = replay(path, seed, args.library)
            if not results[key]["success"] or not results[key]["exact"]:
                print(key, results[key], flush=True)
    if not results:
        parser.error("no routes selected")
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        len(results),
        "routes,",
        sum(r["success"] and r["exact"] for r in results.values()),
        "successful at recorded step",
    )
    if args.compare:
        other = json.loads(args.compare.read_text(encoding="utf-8"))
        print(
            "Different traces:",
            [
                k
                for k in sorted(results.keys() | other.keys())
                if results.get(k) != other.get(k)
            ],
        )
        if results != other:
            raise SystemExit(1)
    if not all(r["success"] and r["exact"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
