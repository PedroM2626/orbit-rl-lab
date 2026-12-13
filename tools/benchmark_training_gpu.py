"""Run matched PPO training processes and measure time to a frozen-policy goal.

The default level is the repository's synthetic flat lab. All arms use the CPU
side of the same GPU build for evaluation. No display driver settings are changed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from profile_cuda_run import python_jobs, sample

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
ARMS = {"cpu": ("cpu", False), "hybrid": ("cuda", False), "gpu": ("cuda", True),
        "native": ("cuda", True), "curriculum": ("cuda", True)}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(history, telemetry, target, controls):
    updates = [row for row in history if "phase" in row]
    evals = [row for row in history if "eval" in row]
    if (not updates or updates[-1]["transitions"] != controls or not evals or evals[-1]["eval"] != "final"
            or evals[-1]["transitions"] != controls or not telemetry or telemetry[-1].get("returncode") != 0):
        raise ValueError("Incomplete learner or telemetry log")
    if any(not math.isfinite(v) for row in updates for v in row.values() if isinstance(v, float)):
        raise ValueError("Non-finite training metric")
    first = None
    for row in evals:
        scores = {key: row[key]["success_rate"] for key in ("greedy", "sampled")}
        if any(not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("Invalid evaluation score")
        if first is None and min(scores.values()) >= target:
            first = dict(controls=row["transitions"], elapsed_s=row["elapsed_s"], **scores)
    samples = [row for row in telemetry if row["event"] == "sample"]
    counts = [len(python_jobs(row)) for row in samples]
    cards = [card for row in samples for card in row["cards"]]
    peak = max(counts, default=0)
    errors = sum(row["event"] == "monitor_error" for row in telemetry)
    return dict(first_goal=first, final=scores, elapsed_s=evals[-1]["elapsed_s"],
                controls_per_s=round(controls / evals[-1]["elapsed_s"]),
                peak_torch_mib=updates[-1].get("cuda_peak_mib"),
                peak_board_mib=max((int(c["memory.used"]) for c in cards if c["memory.used"].isdigit()), default=None),
                peak_python_jobs=peak, samples=len(samples), monitor_errors=errors)


def low_load(timeout):
    import psutil

    deadline = time.monotonic() + timeout
    readings = []
    while time.monotonic() < deadline:
        snapshot = sample()
        cpu = psutil.cpu_percent(interval=1.0)
        gpu = int(snapshot["cards"][0]["utilization.gpu"])
        if not python_jobs(snapshot) and cpu <= 10 and gpu <= 5:
            readings.append([cpu, gpu])
            if len(readings) == 3:
                return readings
        else:
            readings.clear()
    raise RuntimeError("No low-load window. Existing jobs were left running.")


def run(args, seed, arm, library):
    device, gpu = ARMS[arm]
    folder = args.out / f"{arm}_{seed}"
    folder.mkdir()
    monitor = folder / "monitor.jsonl"
    controls = args.envs * 64 * 2 * args.updates
    command = [sys.executable, str(TOOLS / "profile_cuda_run.py"), "--require-idle", "--interval", "1",
               "--log", str(monitor)]
    training = folder
    if arm in ("native", "curriculum"):
        training = folder / "training"
        command += [str(TOOLS / "train_accelerated_ppo.py"), "--native-rollout", "--precision", "bf16",
                    "--updates", str(args.updates)]
        if arm == "curriculum":
            command.append("--curriculum")
    else:
        command += [str(TOOLS / "train_sunshine_secret_pure_rl.py"), "--strict", "--device", device,
                    "--repeat", "2", "--max-transitions", str(controls), "--eval-original"]
        if gpu:
            command.append("--gpu")
    command += ["--out", str(training), "--level", str(args.level), "--variant", args.variant,
                "--steps", "64", "--hidden", "128", "--num-envs", str(args.envs), "--minibatch", "4096",
                "--idle-steps", "180", "--eval-every", "5", "--eval-episodes", "16", "--seed", str(seed)]
    env = dict(os.environ, MARIO_RL_LIBRARY=str(library), MARIO_RL_GPU_LIBRARY=str(library),
               RAYON_NUM_THREADS=str(args.threads), OMP_NUM_THREADS="2")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    before = low_load(args.idle_timeout)
    start = time.perf_counter()
    with (folder / "stdout.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, env=env, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    wall = round(time.perf_counter() - start, 3)
    result = summarize(rows(training / "log.jsonl"), rows(monitor), args.target, controls)
    result.update(seed=seed, arm=arm, process_s=wall, before_cpu_gpu_pct=before)
    if result["monitor_errors"] or not result["samples"] or result["peak_python_jobs"] != int(device == "cuda"):
        raise ValueError(f"Unexpected GPU activity or incomplete monitoring. Inspect {monitor}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/avatar_mario64_lab.json")
    parser.add_argument("--variant", default="mario")
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--target", type=float, default=0.8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["cpu", "hybrid", "gpu"])
    parser.add_argument("--idle-timeout", type=int, default=120)
    args = parser.parse_args()
    if min(args.threads, args.envs, args.updates, args.idle_timeout) < 1 or not 0 < args.target <= 1:
        parser.error("use positive counts and 0 < target <= 1")
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("repeated arm or seed")
    if os.getenv("CUDA_LAUNCH_BLOCKING") == "1":
        parser.error("turn off blocking for performance measurements")
    args.out, args.level = args.out.resolve(), args.level.resolve()
    sys.path.insert(0, str(ROOT / "python"))
    import torch
    from mario_rl.gpu import default_library

    library = default_library().resolve()
    result = dict(level=args.level.name, variant=args.variant, envs=args.envs, updates=args.updates,
                  threshold=args.target, rayon_threads=args.threads, torch=torch.__version__,
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  level_sha256=hashlib.sha256(args.level.read_bytes()).hexdigest(), runs=[])
    args.out.mkdir(parents=True)
    for i, seed in enumerate(args.seeds):
        offset = i % len(args.arms)
        for arm in args.arms[offset:] + args.arms[:offset]:
            record = run(args, seed, arm, library)
            result["runs"].append(record)
            print(json.dumps(record), flush=True)
            temporary = args.out / "results.tmp"
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.out / "results.json")


if __name__ == "__main__":
    main()
