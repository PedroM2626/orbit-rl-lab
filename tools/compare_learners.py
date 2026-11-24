"""Plan or execute sequential, matched-task PPO versus BTR-style experiments.

Uses independent run directories and never resumes the active Claude jobs.
Default seeds are 0,1,2. A small budget validates integration, not superiority.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def comparable(left, right):
    for key in (
        "task_signature",
        "native_library_sha256",
        "collector_sha256",
        "trainer_sha256",
        "source_hashes",
        "requested_transitions",
    ):
        if left[key] != right[key]:
            raise ValueError(f"Cannot compare mismatched {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level", type=Path, default=ROOT / "levels/sweet_sweet_original.json"
    )
    parser.add_argument("--variant", default="")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--obs",
        choices=("vector", "pixels", "features", "avatar", "lidar"),
        default="vector",
    )
    parser.add_argument(
        "--actions",
        choices=["compact21", "platformer54", "sunshine33", "sunshine66"],
        default="compact21",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--transitions", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--start-fraction", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--visual-randomization", action="store_true")
    parser.add_argument("--sensor-range", type=float, default=20.0)
    parser.add_argument("--train-action-noise", type=float, default=0)
    parser.add_argument("--learning-starts", type=int, default=2048)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-cap", type=int, default=3000)
    args = parser.parse_args()
    if args.visual_randomization and args.obs != "pixels":
        parser.error("--visual-randomization requires --obs pixels")
    if not math.isfinite(args.sensor_range) or not 0 < args.sensor_range <= 10000:
        parser.error("--sensor-range must be in (0,10000]")
    if not math.isfinite(args.train_action_noise) or not 0 <= args.train_action_noise <= 1:
        parser.error("--train-action-noise must be in [0,1]")
    if (
        args.num_envs < 1
        or args.transitions < 1
        or args.transitions % args.num_envs
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use positive/divisible counts and distinct seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    commands = []
    for index, seed in enumerate(args.seeds):
        # Alternate the order between seeds to reduce a systematic warm-up bias.
        for algorithm in (("ppo", "btr") if index % 2 == 0 else ("btr", "ppo")):
            directory = args.output / f"seed-{seed}" / algorithm
            command = [
                sys.executable,
                "-u",
                str(ROOT / "examples/train_learner_comparison.py"),
                "--algorithm",
                algorithm,
                "--level",
                str(args.level.resolve()),
                "--variant",
                args.variant,
                "--run-dir",
                str(directory.resolve()),
                "--obs",
                args.obs,
                "--sensor-range",
                str(args.sensor_range),
                "--train-action-noise",
                str(args.train_action_noise),
                "--actions",
                args.actions,
                "--seed",
                str(seed),
                "--num-envs",
                str(args.num_envs),
                "--transitions",
                str(args.transitions),
                "--start-fraction",
                str(args.start_fraction),
                "--device",
                args.device,
                "--torch-threads",
                "1",
                "--learning-starts",
                str(args.learning_starts),
                "--eval-episodes",
                str(args.eval_episodes),
                "--eval-cap",
                str(args.eval_cap),
            ]
            if args.library:
                command += ["--library", str(args.library.resolve())]
            if args.visual_randomization:
                command += ["--visual-randomization"]
            commands.append(
                {
                    "seed": seed,
                    "algorithm": algorithm,
                    "directory": str(directory),
                    "command": command,
                }
            )
    plan = {
        "scope": "Controlled finite-budget experiments; no automatic claim of algorithm superiority",
        "executes": args.execute,
        "seeds": args.seeds,
        "jobs": commands,
    }
    (args.output / "plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf8"
    )
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    rows = []
    for job in commands:
        log = args.output / f"seed-{job['seed']}-{job['algorithm']}.log"
        print(
            json.dumps(
                {"starting": job["algorithm"], "seed": job["seed"], "log": str(log)}
            ),
            flush=True,
        )
        with log.open("w", encoding="utf8") as stream:
            subprocess.run(
                job["command"],
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                check=True,
            )
        summary = json.loads(
            (Path(job["directory"]) / "training_summary.json").read_text()
        )
        rows.append({"seed": job["seed"], **summary})
    for seed in args.seeds:
        manifests = [
            json.loads(
                (args.output / f"seed-{seed}" / algorithm / "manifest.json").read_text()
            )
            for algorithm in ("ppo", "btr")
        ]
        comparable(*manifests)
    report = {"scope": plan["scope"], "matched_tasks": True, "results": rows}
    (args.output / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
