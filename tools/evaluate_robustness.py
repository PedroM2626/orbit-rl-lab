"""Frozen full-start evaluations across seeds, action noise and appearance.

This tool never trains, restores archive starts, uses demonstrations or changes
the checkpoint/level. Deterministic simulator starts can repeat across seeds.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from train_learner_comparison import evaluate
from benchmark_metadata import machine_report, provenance
from mario_rl.env import _find_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--noise", type=float, nargs="+", default=[0, 0.01, 0.05])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--cap", type=int, default=6000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--noisy-network", action="store_true", help="Seeded frozen BTR NoisyNet policy without uniform exploration epsilon")
    parser.add_argument(
        "--appearance", choices=["nominal", "randomized", "both"], default="nominal"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh evaluation report")
    if (
        args.episodes < 1
        or args.cap < 1
        or len(set(args.seeds)) != len(args.seeds)
        or any(s < 0 for s in args.seeds)
    ):
        parser.error("Use positive counts and distinct nonnegative seeds")
    if any(not math.isfinite(n) or not 0 <= n <= 1 for n in args.noise) or len(
        set(args.noise)
    ) != len(args.noise):
        parser.error("Use distinct finite noise probabilities in [0,1]")
    before = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    library = _find_library(args.library)
    native_before = hashlib.sha256(library.read_bytes()).hexdigest()
    sources = [Path(__file__), ROOT / "examples/train_learner_comparison.py"]
    sources += [
        ROOT / "python/mario_rl" / name
        for name in (
            "policy_baseline.py",
            "value_learning.py",
            "rl_task.py",
            "pixels.py",
            "observation_randomization.py",
            "env.py",
            "sensors.py",
        )
    ]
    source_before = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources
    }
    rows = []
    modes = (
        [False, True]
        if args.appearance == "both"
        else [args.appearance == "randomized"]
    )
    for randomize in modes:
        for noise in args.noise:
            for seed in args.seeds:
                row = evaluate(
                    args.checkpoint,
                    args.episodes,
                    args.cap,
                    args.device,
                    seed,
                    args.sample,
                    randomize=randomize,
                    action_noise=noise,
                    library=library,
                    noisy_network=args.noisy_network,
                )
                rows.append(row)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in (
                                "seed",
                                "action_noise",
                                "visual_randomization",
                                "successes",
                                "episodes",
                            )
                        }
                    ),
                    flush=True,
                )
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != before:
        raise RuntimeError(
            "Checkpoint changed during evaluation; results are not one frozen policy"
        )
    if hashlib.sha256(library.read_bytes()).hexdigest() != native_before or any(
        hashlib.sha256(p.read_bytes()).hexdigest()
        != source_before[str(p.relative_to(ROOT))]
        for p in sources
    ):
        raise RuntimeError(
            "Native library or evaluator source changed during the evaluation grid"
        )
    report = {
        **provenance(ROOT),
        "kind": "frozen_full_start_policy_robustness",
        "machine": machine_report(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": before,
        "evaluation_source_sha256": source_before,
        "native_library": str(library),
        "native_library_sha256": native_before,
        "native_source_note": "Worktree Rust hashes identify the evaluator checkout, not a build attestation for the selected frozen native library.",
        "archive_used": False,
        "notice": "Different seeds are not necessarily different initial states. This is simulator policy evidence, not original-game transfer or a confidence guarantee.",
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
