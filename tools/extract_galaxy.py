"""Extract Galaxy StageData/ObjectData locally using an installed DolphinTool.

The source image is opened read-only by DolphinTool. Extracted data stays in
local_assets/ (gitignored); no disc or extracted data is uploaded anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dolphin-tool", type=Path)
    parser.add_argument("--components", nargs="+", choices=["StageData", "ObjectData"], default=["StageData", "ObjectData"])
    parser.add_argument("--reuse", action="store_true", help="Reuse already extracted component directories")
    parser.add_argument("--hash-iso", action="store_true", help="Also SHA256 the entire source image")
    args = parser.parse_args()
    iso = args.iso.resolve()
    if not iso.is_file():
        parser.error(f"Missing source image: {iso}")
    candidate = args.dolphin_tool or shutil.which("DolphinTool") or shutil.which("dolphin-tool")
    if not candidate:
        nearby = iso.parent.parent / "DolphinTool.exe"
        candidate = nearby if nearby.is_file() else None
    if not candidate or not Path(candidate).is_file():
        parser.error("Specify an installed DolphinTool with --dolphin-tool")
    tool = Path(candidate).resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    original = iso.stat()
    with iso.open("rb") as stream:
        game_id = stream.read(6).decode("ascii", errors="replace")
    manifest = {"source_image": str(iso), "game_id": game_id,
                "source_bytes": original.st_size, "source_mtime_ns": original.st_mtime_ns,
                "extractor": str(tool), "extractor_sha256": digest(tool), "components": {}}
    if args.hash_iso:
        manifest["source_sha256"] = digest(iso)
    for component in args.components:
        destination = output / component
        if destination.exists() and not args.reuse:
            parser.error(f"Destination exists: {destination}; use --reuse or a new output directory")
        if not destination.exists():
            command = [str(tool), "extract", "-i", str(iso), "-g", "-s", component, "-o", str(destination), "-q"]
            print(f"Extracting {component} from {iso.name}...", flush=True)
            subprocess.run(command, check=True)
        files = sorted(p for p in destination.rglob("*") if p.is_file())
        if not files:
            raise RuntimeError(f"No files extracted for {component}")
        manifest["components"][component] = {"directory": str(destination), "file_count": len(files),
                                            "bytes": sum(p.stat().st_size for p in files)}
        print(f"{component}: {len(files)} files", flush=True)
    after = iso.stat()
    if (original.st_size, original.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Source image changed during extraction")
    manifest["source_stat_unchanged"] = True
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output / "manifest.json")
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
