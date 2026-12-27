"""The step that gave the DS Tick Tock Clock level its random clock setting.

The level before the step and the level after it are archived together; older DS evidence was
gathered on the earlier one. The only change is the added `star_N_random` and
`hundred_coins_star_N_random` variants and the mechanism meshes that belong to them.
"""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from ds_fixed_clock_evidence import level_before_fixed_clocks

REPORT = "benchmarks/ds_random_clock_20261202.json"
ENTITY_LISTS = ("platforms", "meshes", "collectibles", "switches", "breakables", "enemies", "hazards",
                "poles", "hearts")
# Metadata that describes the clock settings or counts the variants and meshes.
CHANGED_METADATA = ("variant_semantics", "hundred_coin_objectives", "import_report", "original_level_data", "limitations")


def archived_levels(root, report=None):
    root = Path(root)
    if report is None:
        report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        raise ValueError("DS random-clock archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            raise ValueError("DS random-clock archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("DS random-clock archived input changed")
        return (json.loads(archive.read("inputs/level-before.json")),
                json.loads(archive.read("inputs/level-after.json")))


def level_before_random_clock(root, current):
    """The level an older piece of evidence saw, when `current` is the level with the random clock.

    The later steps, the source fixed clocks and the ground pound, are undone first.
    """
    current = level_before_fixed_clocks(root, current)
    path = Path(root) / REPORT
    if not path.is_file():
        return current
    before, after = archived_levels(root)
    return before if current == after else current


def without_random(level):
    """The level with every random-clock variant and mechanism removed."""
    stripped = json.loads(json.dumps(level))
    stripped["variants"] = [v for v in stripped["variants"] if not v["id"].endswith("_random")]
    for name in ENTITY_LISTS:
        kept = []
        for entity in stripped.get(name, []):
            variants = entity.get("variants")
            if variants:
                remaining = [v for v in variants if not v.endswith("_random")]
                if not remaining:
                    continue
                entity["variants"] = remaining
            kept.append(entity)
        stripped[name] = kept
    return stripped


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    if (report["kind"] != "ds_random_clock_added_to_the_level"
            or report["original_game_equivalence"] is not False or report["training_data"] is not False):
        errors.append("DS random-clock scope changed")
    before, after = archived_levels(root, report)
    current = json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if after != level_before_fixed_clocks(root, current):
        errors.append("DS random-clock current level differs from the archived one")
    stripped = without_random(after)
    for key in set(before) | set(stripped):
        if key == "metadata":
            continue
        if before.get(key) != stripped.get(key):
            errors.append(f"DS random-clock step changed {key}")
    keep = lambda level: {k: v for k, v in level["metadata"].items() if k not in CHANGED_METADATA}
    if keep(before) != keep(after):
        errors.append("DS random-clock step changed metadata beyond the clock settings")
    random_ids = {v["id"] for v in after["variants"]} - {v["id"] for v in before["variants"]}
    if not random_ids or any(not v.endswith("_random") for v in random_ids):
        errors.append("DS random-clock added the wrong variants")
    for mesh in after["meshes"]:
        if mesh["id"].endswith("_random") and (mesh.get("motion") or {}).get("ds_clock", {}).get("clock") != "random":
            errors.append(f"DS random-clock mesh {mesh['id']} is not a random-clock mechanism")
    return errors
