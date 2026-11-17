"""Install the author's pinned Dolphin bridge release into an ignored local directory.

The official release SHA-256 is verified before safe ZIP extraction. Existing
emulators and the user's Dolphin profile are never replaced.
"""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TAG = "dolphin-2609a-native-v1"
NAME = "smg-rl-dolphin-2609a-native-win64.zip"
BASE = f"https://github.com/PedroM2626/smg-rl/releases/download/{TAG}/"


def prepare(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / NAME
    expected = (
        urllib.request.urlopen(BASE + NAME + ".sha256", timeout=30)
        .read()
        .decode()
        .split()[0]
        .lower()
    )
    if not archive.exists():
        urllib.request.urlretrieve(BASE + NAME, archive)
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Dolphin release checksum mismatch")
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (output / member.filename).resolve()
            if (
                not target.is_relative_to(output)
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe ZIP member")
        bundle.extractall(output)
    candidates = list(output.rglob("Dolphin.exe"))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one Dolphin executable")
    manifest = {
        "release": TAG,
        "url": BASE + NAME,
        "sha256": actual,
        "executable": str(candidates[0]),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "local_assets/dolphin_bridge"
    )
    print(json.dumps(prepare(parser.parse_args().output), indent=2))
