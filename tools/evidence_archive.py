"""Find the source archive of a report, or say that part of it is not published.

Twenty archives held collision levels taken from the games. The published copies leave those
levels out; `benchmarks/sources/withheld.json` lists what was removed and the hash of every
published copy. The reports keep the hashes of the archives they were written with. A complete
archive can be placed in `local_assets/evidence/`, which git ignores, to run the whole check.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import unittest

REPOSITORY = Path(__file__).resolve().parents[1]
MANIFEST = "benchmarks/sources/withheld.json"


class WithheldEvidence(unittest.SkipTest):
    """The check needs game levels that are not published."""


@lru_cache(maxsize=None)
def withheld():
    path = REPOSITORY / MANIFEST
    return json.loads(path.read_text(encoding="utf-8"))["archives"] if path.is_file() else {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def full_archive(root, name):
    """The complete archive. A changed archive is returned as it is, for the caller to reject."""
    path = Path(root) / name
    entry = withheld().get(Path(name).name)
    if entry is None or not path.is_file() or sha256(path) != entry["published_sha256"]:
        return path
    local = REPOSITORY / "local_assets/evidence" / Path(name).name
    if local.is_file():
        return local
    raise WithheldEvidence(f"{Path(name).name} is published without its game levels")


def manifest_errors(root):
    """Published archives have the listed content, and none came back with a level in it."""
    folder = Path(root) / "benchmarks/sources"
    return [f"Published evidence archive changed: {name}" for name, entry in withheld().items()
            if not (folder / name).is_file()
            or sha256(folder / name) != entry["published_sha256"]]
