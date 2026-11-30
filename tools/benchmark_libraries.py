"""Compare the steps per second of native libraries on identical seeded controls.

  python tools/benchmark_libraries.py NAME=LIBRARY ... [--output REPORT]

For small differences use --cpu, which pins the process and a single simulator thread
to one core: on a processor with fast and economy cores the threaded figures of one
library vary by tens of percent between rounds.

Every library steps the same batches with the same controls. They take turns, in an
order that reverses each round, so that a change in the machine's load reaches all of
them; each figure is the median over the rounds, and each library is also compared
with the first within every round. Nothing else heavy should be running.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from benchmark_metadata import digest, machine_report
from mario_rl import BatchEnv

# The optional N64 responses, with the values the SM64 comparisons measured.
N64_FLAGS = ("n64_turnaround_motion", "n64_touchdown_stop", "n64_landing_recovery", "n64_walking")
LEVELS = (
    ("levels/tick_tock_clock_original.json", True),
    ("levels/ttc_sm64_static.json", True),
    ("levels/tutorial.json", False),
    ("levels/sweet_sweet_original.json", False),
)


def n64_options():
    import compare_sm64_run as run
    return {
        "ground_response": run.MEASURED_GROUND_RESPONSE, "jump_response": run.MEASURED_JUMP_RESPONSE,
        "long_jump_response": run.MEASURED_LONG_JUMP_RESPONSE,
        "backflip_response": run.MEASURED_BACKFLIP_RESPONSE, **{flag: True for flag in N64_FLAGS},
    }


def controls(steps, envs, seed=20261130):
    """Held random controls: a stick direction for eight controls, with A and crouch."""
    rng = np.random.default_rng(seed)
    blocks = (steps + 7) // 8
    values = np.zeros((blocks, envs, 5), np.float32)
    angle = rng.uniform(0, 2 * np.pi, (blocks, envs))
    strength = rng.uniform(0.3, 1.0, (blocks, envs))
    values[..., 0] = np.cos(angle) * strength
    values[..., 1] = np.sin(angle) * strength
    values[..., 2] = rng.random((blocks, envs)) < 0.2
    values[..., 3] = rng.random((blocks, envs)) < 0.08
    return np.repeat(values, 8, axis=0)[:steps]


def pin(cpu):
    """Keep this process on one logical CPU, at high priority."""
    if os.name == "nt":
        kernel = ct.windll.kernel32
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
        kernel.SetPriorityClass.argtypes = [ct.c_void_p, ct.c_uint32]
        process = kernel.GetCurrentProcess()
        if not kernel.SetProcessAffinityMask(process, 1 << cpu):
            raise OSError("Could not pin the process")
        kernel.SetPriorityClass(process, 0x80)
    else:
        os.sched_setaffinity(0, {cpu})


def measure(level, library, actions):
    envs = actions.shape[1]
    with BatchEnv(level, num_envs=envs, library=library) as batch:
        batch.reset(0)
        started = time.perf_counter()
        for step, action in enumerate(actions):
            batch.step(action)
            done = batch.terminated | batch.truncated
            if done.any():
                batch.reset_done(done, step)
        return actions.shape[0] * envs / (time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", nargs="+", metavar="NAME=LIBRARY")
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--level", action="append", help="Replace the default levels")
    parser.add_argument("--options", choices=("off", "on", "both"), default="both")
    parser.add_argument("--cpu", type=int, help="Pin to this logical CPU and use one thread")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu is not None:
        # Each library reads this when it starts its thread pool.
        os.environ["RAYON_NUM_THREADS"] = "1"
        pin(args.cpu)
    libraries = {}
    for item in args.libraries:
        name, path = item.split("=", 1)
        libraries[name] = Path(path).resolve()
    levels = [(level, True) for level in args.level] if args.level else list(LEVELS)
    actions = controls(args.steps, args.envs)
    rows = []
    with TemporaryDirectory() as temporary:
        for relative, mario64 in levels:
            document = json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))
            for mode in ("off", "on"):
                if args.options not in (mode, "both") or mode == "on" and not (
                        mario64 and document.get("physics_profile") == "mario64"):
                    continue
                path = ROOT / relative
                if mode == "on":
                    changed = {**document, "player_physics": {**(document.get("player_physics") or {}),
                                                              **n64_options()}}
                    if "run_speed" not in changed["player_physics"]:
                        course = json.loads((ROOT / "levels/tick_tock_clock_original.json").read_bytes())
                        changed["player_physics"] = {**course["player_physics"], **n64_options()}
                        changed["gravity"] = course["gravity"]
                    path = Path(temporary) / f"{Path(relative).stem}-on.json"
                    path.write_text(json.dumps(changed), encoding="utf-8")
                rates = {name: [] for name in libraries}
                for round_index in range(args.rounds):
                    order = list(libraries) if round_index % 2 == 0 else list(libraries)[::-1]
                    for name in order:
                        rates[name].append(measure(path, libraries[name], actions))
                first = next(iter(libraries))
                row = {"level": relative, "options": mode, "libraries": {}}
                for name, values in rates.items():
                    ratios = np.asarray(values) / np.asarray(rates[first])
                    row["libraries"][name] = {
                        "median_steps_per_second": round(float(np.median(values))),
                        "median_ratio_to_first": round(float(np.median(ratios)), 4),
                        "rounds": [round(v) for v in values],
                    }
                rows.append(row)
                print(f"{Path(relative).stem:28s} {mode:3s} " + "  ".join(
                    f"{name} {entry['median_steps_per_second']:>9,} ({entry['median_ratio_to_first']:.3f})"
                    for name, entry in row["libraries"].items()), flush=True)
    if args.output:
        report = {"envs": args.envs, "batch_steps": args.steps, "rounds": args.rounds,
                  "pinned_cpu": args.cpu, "threads": os.environ.get("RAYON_NUM_THREADS"),
                  "machine": machine_report(),
                  "libraries_sha256": {name: digest(path) for name, path in libraries.items()}, "rows": rows}
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=1)
            stream.write("\n")


if __name__ == "__main__":
    main()
