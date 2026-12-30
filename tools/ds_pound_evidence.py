"""The step that gave the DS Tick Tock Clock level its measured ground pound.

The level before and after are archived together; older DS evidence was gathered on the earlier ones. The
only change is the `ground_pound_response` key of `player_physics`.
"""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive

REPORT = "benchmarks/ds_ground_pound_20261202.json"


def archived_levels(root, report=None):
    root = Path(root)
    if report is None:
        report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        raise ValueError("DS ground-pound archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            raise ValueError("DS ground-pound archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("DS ground-pound archived input changed")
        return (json.loads(archive.read("inputs/level-before.json")),
                json.loads(archive.read("inputs/level-after.json")))


def level_before_solid_bricks(current, rom_path=None):
    """The level before 23 December 2026, when a brick was a smaller target half its height too low and nobody hit it.

    That step gave each brick a solid mesh and a signal, its size, and the place of its middle. Since 26 December the size also
    reaches a little outside the mesh, so that a pound on the solid brick breaks it. Since 30 December a coin block also breaks when hit from below, which its import
    record says. Undoing all three needs no archive.
    """
    solid = {block["id"] + "_solid" for block in current.get("breakables", [])}
    halves = {mesh["id"]: max(v[1] for v in mesh["vertices"]) for mesh in current["meshes"] if mesh["id"] in solid}
    if not solid or solid != set(halves):
        return current
    level = {**current, "meshes": [mesh for mesh in current["meshes"] if mesh["id"] not in solid]}
    for key in ("breakables", "collectibles", "provenance", "metadata"):
        level[key] = json.loads(json.dumps(current[key]))
    lowered = {}
    for block in level["breakables"]:
        x, y, z = block["position"]
        lowered[x, y, z] = [x, round(y - halves[block["id"] + "_solid"], 6), z]
        block["position"], block["size"] = lowered[x, y, z], [1.5] * 3
        block.pop("break_signal")
        if block.get("attack") == "head_hit":
            block.pop("attack")
    for record in level["metadata"].get("import_report", {}).get("mapped_records", []):
        record["reason"] = record["reason"].replace("; broken by a head hit from below or ground pound from above.",
                                                    "; broken by a ground pound in the framework.")
    for coin in level["collectibles"]:
        if "_block_coins_" in coin["id"]:
            coin["position"] = lowered.get(tuple(coin["position"]), coin["position"])
    if rom_path is not None:  # the folder of the game on the disk that imported it
        level["provenance"]["source_rom"]["path"] = rom_path
    return level


def level_before_ground_pound(root, current):
    """The level an older piece of evidence saw, when `current` is the level with the ground pound."""
    path = Path(root) / REPORT
    if not path.is_file():
        return current
    before, after = archived_levels(root)
    current = level_before_solid_bricks(current, after["provenance"]["source_rom"]["path"])
    return before if current == after else current


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    if (report["kind"] != "ds_ground_pound_added_to_the_level"
            or report["original_game_equivalence"] is not False or report["training_data"] is not False):
        errors.append("DS ground-pound scope changed")
    before, after = archived_levels(root, report)
    current = json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if after != level_before_solid_bricks(current, after["provenance"]["source_rom"]["path"]):
        errors.append("DS ground-pound current level differs from the archived one")
    plain = {k: v for k, v in after["player_physics"].items() if k != "ground_pound_response"}
    if (plain != before["player_physics"] or {**after, "player_physics": 0} != {**before, "player_physics": 0}
            or "ground_pound_response" not in after["player_physics"]
            or "ground_pound_response" in before["player_physics"]):
        errors.append("DS ground-pound step changed more than the ground pound response")
    return errors
