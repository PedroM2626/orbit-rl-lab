"""Record GPU telemetry outside a learner process so a CUDA failure leaves diagnostics."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def query(kind, columns):
    result = subprocess.run(["nvidia-smi", f"--query-{kind}={','.join(columns)}",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True,
                            timeout=8, check=True)
    return [dict(zip(columns, fields)) for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
            if fields]


def sample():
    cards = query("gpu", ["uuid", "driver_version", "memory.used", "memory.total",
                          "temperature.gpu", "utilization.gpu"])
    jobs = query("compute-apps", ["gpu_uuid", "pid", "process_name", "used_memory"])
    for job in jobs:
        job["process_name"] = Path(job["process_name"]).name
    return dict(cards=cards, processes=jobs)


def python_jobs(snapshot):
    return [job for job in snapshot["processes"] if job["process_name"].lower().startswith("python")]


def try_reserve(handle):
    """Serialize guarded launches, including the interval before CUDA creates a context."""
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--blocking", action="store_true", help="synchronous CUDA calls for diagnosis only")
    parser.add_argument("--require-idle", action="store_true", help="refuse to start if another Python job uses CUDA")
    parser.add_argument("--wait-idle", type=int, default=0,
                        help="wait up to this many seconds for other Python CUDA jobs (implies --require-idle)")
    parser.add_argument("script", type=Path, nargs="?", help="omit for a single telemetry sample")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 1 <= args.interval <= 3600:
        parser.error("interval must be between one second and one hour")
    if args.wait_idle < 0:
        parser.error("--wait-idle must be nonnegative")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x", encoding="utf-8") as log, ExitStack() as resources:
        def record(event, **fields):
            row = dict(timestamp=datetime.now(timezone.utc).isoformat(), event=event, **fields)
            log.write(json.dumps(row) + "\n")
            log.flush()

        guarded = args.script is not None and (args.require_idle or args.wait_idle > 0)
        deadline = time.monotonic() + args.wait_idle
        if guarded:
            # Closing the file releases the OS lock, including on process exit.
            path = Path(tempfile.gettempdir()) / "mario_rl_cuda.lock"
            handle = resources.enter_context(path.open("a+b"))
        reserved = False
        while True:
            if guarded and not reserved:
                reserved = try_reserve(handle)
            before = sample()
            if not guarded or (reserved and not python_jobs(before)):
                break
            reason = "another guarded run" if not reserved else "another Python CUDA process"
            left = deadline - time.monotonic()
            if left <= 0:
                record("before", **before)
                record("blocked", reason=reason)
                print(f"GPU busy ({reason}). No training started.", file=sys.stderr)
                return 2
            record("waiting", reason=reason, seconds_left=round(left, 2))
            time.sleep(min(args.interval, left))
        record("before", **before)
        if args.script is None:
            return 0
        env = os.environ.copy()
        if args.blocking:
            env["CUDA_LAUNCH_BLOCKING"] = "1"
        child = subprocess.Popen([sys.executable, "-u", str(args.script), *args.args], env=env)
        record("start", pid=child.pid, script=args.script.name, blocking=env.get("CUDA_LAUNCH_BLOCKING") == "1")
        peak_python_jobs = len(python_jobs(before))
        samples = errors = 0
        while child.poll() is None:
            try:
                child.wait(timeout=args.interval)
            except subprocess.TimeoutExpired:
                try:
                    data = sample()
                    # The Windows venv launcher and the Python GPU worker can
                    # have different PIDs. Count CUDA clients, not child PIDs.
                    count = len(python_jobs(data))
                    samples += 1
                    if count > 1 and peak_python_jobs < 2:
                        print("Concurrent Python CUDA jobs detected during this run.", file=sys.stderr)
                    peak_python_jobs = max(peak_python_jobs, count)
                    record("sample", python_jobs=count, **data)
                except (OSError, subprocess.SubprocessError) as error:
                    errors += 1
                    record("monitor_error", message=str(error))
        record("exit", returncode=child.returncode, peak_python_jobs=peak_python_jobs,
               samples=samples, monitor_errors=errors)
        return child.returncode


if __name__ == "__main__":
    sys.exit(main())
