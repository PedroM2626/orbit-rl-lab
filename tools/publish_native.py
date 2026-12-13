"""Publish an already built native library without replacing a loaded DLL.

New Python/editor processes choose the newest published or regular release
library. Existing processes retain their loaded library. A later ordinary cargo
build takes precedence by modification time. MARIO_RL_LIBRARY overrides selection.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def publish(library, root, *, gpu=False):
    library = Path(library).resolve()
    root = Path(root).resolve()
    payload_hash = hashlib.sha256(library.read_bytes()).hexdigest()
    directory = root / "target" / ("gpu/release" if gpu else "release")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{library.stem}-native-{payload_hash[:16]}{library.suffix}"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != payload_hash:
            raise ValueError(
                f"Content-addressed native artifact has unexpected contents: {target}"
            )
        return target
    # Publish complete bytes atomically; never truncate an artifact in use.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copyfile(library, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--gpu", action="store_true", help="Install an already built CUDA library for new GPU jobs")
    a = p.parse_args()
    print(publish(a.library, a.root, gpu=a.gpu))


if __name__ == "__main__":
    main()
