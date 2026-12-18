"""Local CI parity runner replicating `.github/workflows/check.yml`.

Executes every verification gate (Rust formatting, Clippy `-D warnings`, full Rust tests,
release validation, Python syntax check, documentation audit, pending-work inventory check,
Node editor checks, full Python `unittest discover`, Gym smoke check, and scripted tutorial)
and emits a timestamped JSON report for auditable local verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _default_gnu_bin() -> str | None:
    candidates = [
        Path(r"C:\msys64\mingw64\bin"),
        Path(r"C:\msys64\ucrt64\bin"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "mario-rl" / "w64devkit" / "bin",
        Path(os.environ.get("USERPROFILE", "")) / ".local" / "share" / "mario-rl-tools" / "w64devkit" / "bin",
    ]
    for c in candidates:
        if (c / "dlltool.exe").is_file():
            return str(c)
    return None


def _run_step(name: str, cmd: list[str], env: dict[str, str], timeout: int = 300) -> dict[str, object]:
    t0 = time.perf_counter()
    r = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env
    )
    elapsed = round(time.perf_counter() - t0, 3)
    tail_out = (r.stdout or "").strip()[-800:]
    tail_err = (r.stderr or "").strip()[-800:]
    return {
        "name": name,
        "command": " ".join(cmd),
        "returncode": int(r.returncode),
        "passed": r.returncode == 0,
        "elapsed_s": elapsed,
        "stdout_tail": tail_out,
        "stderr_tail": tail_err,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--toolchain", default="1.100.0-x86_64-pc-windows-gnu")
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "ci_local_verification_20261216.json")
    p.add_argument("--skip-build", action="store_true", help="skip cargo build --release if already up to date")
    args = p.parse_args(argv)

    env = os.environ.copy()
    gnu_bin = _default_gnu_bin()
    if gnu_bin:
        env["PATH"] = f"{gnu_bin};{env.get('PATH', '')}"
    env.setdefault("CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER", "rust-lld")
    env.setdefault("RAYON_NUM_THREADS", "8")
    env.setdefault("OMP_NUM_THREADS", "1")
    py_path = str(ROOT / "python")
    env["PYTHONPATH"] = f"{py_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_path

    py_exe = sys.executable
    tc = [f"+{args.toolchain}"] if args.toolchain else []
    node_tests = [str(x.relative_to(ROOT)) for x in sorted((ROOT / "tests").glob("editor*.test.mjs"))]

    steps_spec: list[tuple[str, list[str], int]] = [
        ("cargo_fmt_check", ["cargo", *tc, "fmt", "--all", "--check"], 120),
        ("cargo_clippy_warnings_as_errors", ["cargo", *tc, "clippy", "--all-targets", "--", "-D", "warnings"], 240),
        ("cargo_test_all", ["cargo", *tc, "test"], 300),
        ("cargo_validate_levels", ["cargo", *tc, "run", "--release", "-q", "--", "validate"], 600),
        ("python_compileall", [py_exe, "-m", "compileall", "-q", "python", "tools", "examples", "editor", "tests"], 120),
        ("audit_docs_check", [py_exe, "tools/audit_docs.py", "--check"], 120),
        ("pending_work_check", [py_exe, "tools/pending_work.py", "--check"], 120),
        ("editor_js_syntax", ["node", "--check", "editor/app.js"], 60),
        ("editor_js_tests", ["node", "--test", *node_tests], 120),
        ("python_unittest_discover", [py_exe, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"], 3600),
        ("gym_smoke_check", [py_exe, "examples/smoke.py", "--gym-check"], 120),
        ("scripted_tutorial_both", [py_exe, "examples/scripted_tutorial.py", "--variant", "both"], 120),
    ]
    if not args.skip_build:
        steps_spec.insert(3, ("cargo_build_release", ["cargo", *tc, "build", "--release"], 300))

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    results = []
    all_ok = True
    for name, cmd, timeout in steps_spec:
        if cmd[0] == "node" and not shutil.which("node"):
            continue
        print(f"[ci-local] running {name}...", flush=True)
        row = _run_step(name, cmd, env, timeout=timeout)
        results.append(row)
        tag = "PASS" if row["passed"] else f"FAIL (rc={row['returncode']})"
        print(f"  -> {tag} in {row['elapsed_s']}s", flush=True)
        if not row["passed"]:
            all_ok = False

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "toolchain": args.toolchain,
        "python": sys.version.split()[0],
        "all_passed": all_ok,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_steps": len(results),
        "steps": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved local CI report to {args.out} (all_passed={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
