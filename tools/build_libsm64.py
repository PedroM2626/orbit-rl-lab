"""Build the optional, separately licensed libsm64 movement reference library.

Sources/build outputs remain in ignored local_assets/. No Rust sources, global
toolchains or game ROMs are changed. MinGW GCC builds just the shared library;
SDL, GLEW, OpenGL and audio devices are not required.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/libsm64/libsm64.git"
REVISION = "fd11813208272b4271d92bd92feb8f3fdbe61be5"
SOURCE_DIRS = ("src", "src/decomp", "src/decomp/engine", "src/decomp/include/PR", "src/decomp/game",
               "src/decomp/pc", "src/decomp/pc/audio", "src/decomp/mario", "src/decomp/tools", "src/decomp/audio")


def run(command, *, cwd, env=None):
    result = subprocess.run([str(x) for x in command], cwd=cwd, env=env, capture_output=True, text=True,
                            encoding="utf8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(str(x) for x in command[:4])}\n{result.stdout}\n{result.stderr}")
    return result


def compiler_path(explicit=None):
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise RuntimeError(f"Compiler not found: {candidate}")
        return candidate.resolve()
    candidates = [shutil.which("gcc"), "C:/msys64/mingw64/bin/gcc.exe", "C:/msys64/ucrt64/bin/gcc.exe"]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item).resolve()
    raise RuntimeError("No GCC found; provide --cc or install an isolated MinGW toolchain")


def build(source, *, cc=None, jobs=4, fetch=False):
    source = Path(source).resolve()
    if not source.exists():
        if not fetch:
            raise RuntimeError(f"No libsm64 source at {source}; use --fetch for the pinned public source")
        source.mkdir(parents=True)
        run(["git", "init"], cwd=source)
        run(["git", "remote", "add", "origin", REPOSITORY], cwd=source)
        run(["git", "fetch", "--depth", "1", "origin", REVISION], cwd=source)
        run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=source)
    required = [source / "src/libsm64.h", source / "src/libsm64.c", source / "LICENSE.md"]
    if not all(path.is_file() for path in required):
        raise RuntimeError("Source does not contain the libsm64 API and license files")
    generated = source / "src/decomp/mario"
    if not generated.resolve().is_relative_to(source):
        raise RuntimeError("Generated Mario geometry path escapes the source directory")
    if not all((generated / name).is_file() for name in ("geo.inc.c", "model.inc.c", "geo.inc.h", "model.inc.h")):
        importer = source / "import-mario-geo.py"
        if not importer.is_file():
            raise RuntimeError("Upstream Mario geometry importer is absent")
        # Upstream importer recreates ONLY source/src/decomp/mario; its resolved
        # absolute target was checked above. It fetches two pinned public C files.
        print("Preparing upstream Mario geometry C sources (two pinned public source downloads)...", flush=True)
        result = run([sys.executable, importer.name], cwd=source)
        print(result.stdout.strip(), flush=True)
    compiler = compiler_path(cc)
    environment = os.environ.copy()
    environment["PATH"] = str(compiler.parent) + os.pathsep + environment.get("PATH", "")
    build_dir = source / "build_reference"
    object_dir = build_dir / "objects"
    object_dir.mkdir(parents=True, exist_ok=True)
    filename = "libsm64.dll" if os.name == "nt" else "libsm64.dylib" if sys.platform == "darwin" else "libsm64.so"
    distribution_dir = source / "dist"
    distribution_dir.mkdir(parents=True, exist_ok=True)
    destination = distribution_dir / filename
    flags = ["-O3", "-std=gnu11", "-fno-strict-aliasing", "-fPIC", "-fvisibility=hidden",
             "-DSM64_LIB_EXPORT", "-DGBI_FLOATS", "-DVERSION_US", "-DNO_SEGMENTED_MEMORY", "-I", "src/decomp/include"]
    sources = sorted({path for directory in SOURCE_DIRS for path in (source / directory).glob("*.c")})
    if not sources:
        raise RuntimeError("No libsm64 C translation units found")
    print(f"Compiling {len(sources)} C translation units with {compiler.name}, jobs={jobs}...", flush=True)
    objects, messages = [], []

    def compile_one(path):
        relative = path.relative_to(source).as_posix()
        target = object_dir / (hashlib.sha256(relative.encode()).hexdigest()[:20] + ".o")
        result = run([compiler, *flags, "-c", relative, "-o", target], cwd=source, env=environment)
        return relative, target, result.stdout + result.stderr

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        futures = [executor.submit(compile_one, path) for path in sources]
        for future in as_completed(futures):
            relative, target, log = future.result()
            objects.append(target)
            if log:
                messages.append(f"\n{relative}\n{log}")
    print("Linking optional movement reference library...", flush=True)
    run([compiler, "-shared", "-o", destination, *sorted(objects), "-lm", "-static-libgcc"], cwd=source, env=environment)
    (build_dir / "compiler.log").write_text("".join(messages), encoding="utf8")
    revision = run(["git", "rev-parse", "HEAD"], cwd=source).stdout.strip()
    manifest = {"repository": REPOSITORY, "revision": revision, "compiler": str(compiler), "flags": flags,
                "library": str(destination), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "source_files": len(sources), "geometry_generation_skipped": False,
                "notice": "Optional third-party movement reference, separately licensed. libsm64 calls share mutable global state and require serialized access."}
    (build_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(f"Built {destination}", flush=True)
    print(f"Source revision {revision}; compiler warnings/logs: {build_dir / 'compiler.log'}", flush=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "local_assets/libsm64")
    parser.add_argument("--cc", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fetch", action="store_true", help="Fetch a pinned libsm64 checkout if source directory is absent")
    args = parser.parse_args(argv)
    try:
        build(args.source, cc=args.cc, jobs=args.jobs, fetch=args.fetch)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"libsm64 reference build failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
