"""Build a game-data-free native SDK ZIP and verify it after extraction.

Only an explicit allowlist is packaged: the native library, Python SDK, editor,
authored tutorial, license/header and smoke example. No ROMs, imported levels,
emulator profiles, recordings or checkpoints are included.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(root, library, output, with_visual_pack=False):
    root, library, output = (
        Path(root).resolve(),
        Path(library).resolve(),
        Path(output).resolve(),
    )
    if output.exists():
        raise FileExistsError("Choose a new SDK archive path")
    native_name = {
        ".dll": "mario_rl.dll",
        ".so": "libmario_rl.so",
        ".dylib": "libmario_rl.dylib",
    }.get(library.suffix)
    if native_name is None or not library.is_file():
        raise ValueError("Select a built mario_rl native library")
    # A loaded/versioned build can have another source filename. The portable
    # SDK keeps a canonical bundled name, independent of the publication path.
    files = {"target/release/" + native_name: library}
    for base in ("python", "editor"):
        for source in (root / base).rglob("*"):
            if (
                not source.is_file()
                or "__pycache__" in source.parts
                or any(p.startswith(".") for p in source.relative_to(root).parts)
                or any(
                    p.lower().endswith((".egg-info", ".dist-info"))
                    for p in source.relative_to(root).parts
                )
            ):
                continue
            if source.suffix.lower() not in (
                ".py",
                ".toml",
                ".md",
                ".js",
                ".mjs",
                ".css",
                ".html",
                ".txt",
            ):
                continue
            if not source.resolve().is_relative_to(root / base):
                raise ValueError("SDK sources must stay inside the selected root")
            files[source.relative_to(root).as_posix()] = source
    pack = root / "editor" / "visual_pack"
    if with_visual_pack:
        # Optional, large (5-40 MB) procedurally generated textures for the
        # editor's Detailed style. Off by default; the editor works without it.
        if not (pack / "manifest.json").is_file():
            raise ValueError(
                "No visual pack to include; run tools/visual_pack.py build first"
            )
        for source in pack.rglob("*"):
            if source.is_file() and source.suffix.lower() in (".png", ".json"):
                if not source.resolve().is_relative_to(pack.resolve()):
                    raise ValueError("Visual pack files must stay inside the pack")
                files[source.relative_to(root).as_posix()] = source
    for name in (
        "LICENSE",
        "include/mario_rl.h",
        "levels/tutorial.json",
        "examples/smoke.py",
    ):
        files[name] = root / name
    if (root / "tools/enemy_ai_catalog.py").is_file():
        files["tools/enemy_ai_catalog.py"] = root / "tools/enemy_ai_catalog.py"
    if (root / "tools/join_stages.py").is_file():
        files["tools/join_stages.py"] = root / "tools/join_stages.py"
    if (root / "tools/visual_pack.py").is_file():
        files["tools/visual_pack.py"] = root / "tools/visual_pack.py"
    payload = {name: source.read_bytes() for name, source in files.items()}
    payload["README_SDK.md"] = (
        "# Mario RL native SDK\n\n"
        "This archive contains a native library for "
        + platform.system()
        + " "
        + platform.machine()
        + ", the Python SDK, "
        "offline editor and the project's authored tutorial. Imported game levels and ROMs are excluded.\n\n"
        + (
            "The optional Detailed-visuals pack is included (editor/visual_pack).\n\n"
            if with_visual_pack
            else "The optional Detailed-visuals pack is NOT included; the editor works without it. "
            "Generate it from the editor's Visuals tab or with `python tools/visual_pack.py build`.\n\n"
        )
        + "Requires a matching 64-bit Python installation. From the extracted directory:\n\n"
        "```\npython -m pip install -e python\npython examples/smoke.py --level levels/tutorial.json --num-envs 4 --steps 64\n"
        "python editor/server.py\n```\n\nOpen http://127.0.0.1:8765 for the editor. "
        "The SDK discovers its bundled library in target/release. Install python[gym] for Gymnasium, "
        "or python[train] for the optional PyTorch interfaces. The library must match the host OS/CPU; "
        "this package was verified on the build host, not on every supported OS version. "
        "MANIFEST.json lists the SHA-256 of every packaged file.\n"
    ).encode()
    manifest = {
        "schema_version": 1,
        "kind": "native-sdk",
        "system": platform.system(),
        "machine": platform.machine(),
        "native_library": "target/release/" + native_name,
        "game_assets_included": False,
        "visual_pack_included": bool(with_visual_pack),
        "files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(payload.items())
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".zip", delete=False
    ) as temp:
        pending = Path(temp.name)
    try:
        with zipfile.ZipFile(
            pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for name, data in sorted(payload.items()):
                archive.writestr(name, data)
            archive.writestr("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
        os.replace(pending, output)
    finally:
        pending.unlink(missing_ok=True)
    return manifest


def verify(path, native=True):
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate SDK archive members")
        for info in archive.infolist():
            target = (root / info.filename).resolve()
            if (
                not target.is_relative_to(root)
                or (info.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe SDK archive member")
        manifest = json.loads(archive.read("MANIFEST.json"))
        if manifest.get("schema_version") != 1 or set(names) != set(
            manifest["files"]
        ) | {"MANIFEST.json"}:
            raise ValueError("SDK manifest and file inventory disagree")
        for name, entry in manifest["files"].items():
            data = archive.read(name)
            if (
                len(data) != entry["bytes"]
                or hashlib.sha256(data).hexdigest() != entry["sha256"]
            ):
                raise ValueError(f"SDK checksum mismatch: {name}")
        archive.extractall(root)
        result = {
            "archive": str(Path(path).resolve()),
            "files": len(manifest["files"]),
            "checksums_verified": True,
            "native_verified": False,
        }
        if native:
            env = os.environ.copy()
            env.pop("MARIO_RL_LIBRARY", None)
            env.pop("PYTHONPATH", None)
            # The SDK must load its own library, independently of a MinGW PATH.
            env["PATH"] = os.pathsep.join(
                p
                for p in env.get("PATH", "").split(os.pathsep)
                if "msys64" not in p.lower()
            )
            code = """import json,sys
from pathlib import Path
sys.path.insert(0,str(Path('python').resolve()))
import numpy as np
from mario_rl import BatchEnv
with BatchEnv('levels/tutorial.json',num_envs=4) as env:
 assert env.library_path.is_relative_to(Path.cwd())
 with env.snapshot() as saved:
  env.step(np.zeros((4,5),np.float32));env.restore(saved)
 frame=env.render(48,48,1)
 assert frame.shape==(4,48,48,1) and np.isfinite(env.observations).all()
 ranges=None
 if hasattr(env._lib,'mrl_raycast'):
  before=env.observations.copy()
  ranges=env.sense()
  assert ranges.shape==(4,12) and np.isfinite(ranges).all() and (ranges>=0).all() and (ranges<=20).all()
  assert np.array_equal(before,env.observations)
 print(json.dumps({'library':env.library_path.name,'render_shape':list(frame.shape),'raycast_shape':None if ranges is None else list(ranges.shape)}))
"""
            completed = subprocess.run(
                [sys.executable, "-c", code],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if completed.returncode:
                raise RuntimeError(
                    "Extracted SDK failed its native check: " + completed.stderr[-3000:]
                )
            result.update(native_verified=True, native=json.loads(completed.stdout))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--checksums-only", action="store_true")
    parser.add_argument(
        "--with-detailed-visuals",
        action="store_true",
        help="also bundle editor/visual_pack (optional, 5-40 MB; off by default)",
    )
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify, not args.checksums_only)))
        return
    if not args.library or not args.output:
        parser.error("Use --library and --output, or --verify")
    manifest = package(ROOT, args.library, args.output, args.with_detailed_visuals)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "files": len(manifest["files"]),
                "game_assets_included": False,
                "visual_pack_included": manifest["visual_pack_included"],
            }
        )
    )


if __name__ == "__main__":
    main()
