"""Evaluate fresh full-start PPO checkpoints locally, without any learning in the emulator.

Each output folder contains a frozen checkpoint and the trace from a clean start.
One emulator at a time. Stops per run at the first win or the final checkpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
COURSES = {"spinning_spinning": ("twisty", 3500), "scenario_1": ("sweet-sweet", 3500),
           "course_before_bowser": ("center", 14000), "star_4_fast": ("ttc", 14000)}


def eligible(row):
    return (row.get("phase") == "pure" and row.get("curriculum_stage") == 0
            and row.get("spawn_successes", 0) > 0)


def completed(course, row, trace):
    if not row["complete"] or row["dead"] or row.get("assisted", 0):
        return False
    if course == "center":
        from center_course import CenterCourse
        gate = CenterCourse()
        for i, state in enumerate(trace):
            if gate.update(state):
                return i == row["decisions"] and not row["game_complete"]
        return False
    return bool(row["game_complete"] and (course != "ttc" or
                any(s.get("state") == "0x210734c" for s in trace)))


def evaluate(args, run, training, rows):
    import torch
    course, limit = COURSES[training["variant"]]
    base = args.output / run.name
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / "copy.tmp"
    # latest.pt is atomically replaced by the trainer. Match its internal
    # update number with the matching metrics, including during concurrent saves.
    shutil.copyfile(run / "latest.pt", tmp)
    saved = torch.load(tmp, map_location="cpu", weights_only=True)
    step = saved["update"]
    row = rows.get(step)
    if not row or not eligible(row):
        tmp.unlink()
        return None
    folder = base / str(step)
    folder.mkdir(exist_ok=True)
    dest = folder / "latest.pt"
    if dest.exists() and tmp.read_bytes() != dest.read_bytes():
        raise ValueError(f"Different weights already stored at {dest}")
    tmp.replace(dest)
    shutil.copyfile(run / "training_args.json", folder / "training_args.json")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    (folder / "metrics.json").write_text(json.dumps(dict(row, sha256=sha), indent=2))
    python = args.ds if course == "ttc" else args.wii
    for mode in ("greedy", "sample7"):
        out = folder / mode
        result = out / "result.json"
        spec = f"dolphin_policies:SimulatorPolicy:{dest.as_posix()}@{mode}"
        if not result.exists():
            if out.exists():
                out.rename(folder / f"{mode}-incomplete-{time.time_ns()}")
            cmd = [str(python), "-u", "tools/dolphin_robustness.py", course, spec, str(out),
                   "--workers", "1", "--limit", str(limit), "--delays", "0", "1", "8", "37"]
            print(course, step, mode, sha, flush=True)
            with (folder / f"{mode}.log").open("a") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        data = json.loads(result.read_text())
        if data["course"] != course or data["policy"] != spec:
            raise ValueError("Unexpected evaluation metadata")
        for trial in data["rows"]:
            if not trial["complete"]:
                continue
            trace = out / trial["trace"]
            with trace.open() as stream:
                if completed(course, trial, map(json.loads, stream)):
                    receipt = dict(course=course, model_sha256=sha, mode=mode, update=step,
                                   result=str(result), trial=trial,
                                   trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
                    (base / "win.json").write_text(json.dumps(receipt, indent=2))
                    print("Verified", receipt, flush=True)
                    return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--wii", type=Path, required=True)
    parser.add_argument("--ds", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    pending = set(args.runs)
    seen = {}
    while pending:
        for run in sorted(pending):
            if (args.output / run.name / "win.json").exists():
                pending.remove(run)
                continue
            training = json.loads((run / "training_args.json").read_text())
            log = run / "log.jsonl"
            if time.time() - log.stat().st_mtime > 3600:
                print("Inactive run", run, flush=True)
                pending.remove(run)
                continue
            checkpoint = run / "latest.pt"
            if not checkpoint.exists():
                continue
            stamp = checkpoint.stat().st_mtime_ns
            if seen.get(run) == stamp:
                continue
            with log.open() as stream:
                rows = {r["update"]: r for line in stream if line.endswith("\n")
                        for r in [json.loads(line)] if r.get("phase") == "pure"}
            if not rows:
                continue
            latest = rows[max(rows)]
            final = latest["update"] == training["updates"]
            if not eligible(latest):
                if final:
                    pending.remove(run)
                continue
            try:
                win = evaluate(args, run, training, rows)
            except (subprocess.CalledProcessError, PermissionError) as error:
                print(run, error, file=sys.stderr, flush=True)
                continue
            if win is not None:
                seen[run] = stamp
                if win or final:
                    pending.remove(run)
        if not args.watch:
            break
        if pending:
            time.sleep(45)


if __name__ == "__main__":
    main()
