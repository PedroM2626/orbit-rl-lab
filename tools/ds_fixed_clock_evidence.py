"""The step that moved the DS Tick Tock Clock's slow and fast mechanisms from mean rates to their source state machines.

The level before the step and the level after it are archived together; older DS evidence was gathered on the
earlier one. The step changes only the motion of the cog (hand), rotate block, pendulum and plunger meshes of the
slow and fast variants: the stopped clock and the gears, platforms, belts and elevators were exact already. The
ground pound is a later step (`ds_pound_evidence`) and is undone first.
"""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from ds_pound_evidence import level_before_ground_pound, level_before_solid_bricks

REPORT = "benchmarks/ds_fixed_clocks_20261202.json"
ACTORS = ("hand", "cube", "pendulum", "plunger")
CHANGED_MESH_KEYS = {"motion", "motion_reference", "position"}


def archived_levels(root, report=None):
    root = Path(root)
    if report is None:
        report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        raise ValueError("DS fixed-clock archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            raise ValueError("DS fixed-clock archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("DS fixed-clock archived input changed")
        return (json.loads(archive.read("inputs/level-before.json")),
                json.loads(archive.read("inputs/level-after.json")))


def level_before_fixed_clocks(root, current):
    """The level an older piece of evidence saw, when `current` is the level with the source fixed clocks.

    A later step, the ground pound, is undone first when `current` is the level that has it.
    """
    current = level_before_ground_pound(root, current)
    path = Path(root) / REPORT
    if not path.is_file():
        return current
    before, after = archived_levels(root)
    return before if current == after else current


def replaced_route(root, clock, archived, current):
    """A route searched again because this step moved the mechanisms of its clock.

    The older proof then stands for its archived route on the level it saw. The stopped clock was not
    touched, so its routes must stay the archived ones, except those that walked through a brick and were
    recorded again when the bricks became solid.
    """
    if archived["controls"] == current["controls"]:
        return False
    root = Path(root)
    kept = ("variant", "character", "simulation_seed", "required_collected", "required_activated_switches")
    if clock not in ("slow", "fast") and "rerouted" not in current.get("provenance", {}):
        return False
    level = json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if "rerouted" in current.get("provenance", {}):
        return (level_before_solid_bricks(level) is not level
                and all(archived.get(key) == current.get(key) for key in kept))
    level = level_before_ground_pound(root, level)
    return (level_before_fixed_clocks(root, level) != level
            and all(archived.get(key) == current.get(key) for key in kept))


def changed_meshes(before, after):
    old = {mesh["id"]: mesh for mesh in before["meshes"]}
    new = {mesh["id"]: mesh for mesh in after["meshes"]}
    if set(old) != set(new):
        return None
    return [i for i in old if old[i] != new[i]]


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    if (report["kind"] != "ds_fixed_clocks_follow_the_source_state_machines"
            or report["original_game_equivalence"] is not False or report["training_data"] is not False):
        errors.append("DS fixed-clock scope changed")
    before, after = archived_levels(root, report)
    current = json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if after != level_before_ground_pound(root, current):
        errors.append("DS fixed-clock current level differs from the archived one")
    if {k: v for k, v in before.items() if k != "meshes"} != {k: v for k, v in after.items() if k != "meshes"}:
        errors.append("DS fixed-clock step changed more than the meshes")
    changed = changed_meshes(before, after)
    if changed is None:
        errors.append("DS fixed-clock step changed the set of meshes")
        return errors
    old = {mesh["id"]: mesh for mesh in before["meshes"]}
    new = {mesh["id"]: mesh for mesh in after["meshes"]}
    for mesh_id in changed:
        keys = {k for k in set(old[mesh_id]) | set(new[mesh_id]) if old[mesh_id].get(k) != new[mesh_id].get(k)}
        spec = (new[mesh_id].get("motion") or {}).get("ds_clock") or {}
        setting = (new[mesh_id].get("motion_reference") or {}).get("clock_setting")
        if not keys <= CHANGED_MESH_KEYS or spec.get("actor") not in ACTORS or setting not in (0, 1):
            errors.append(f"DS fixed-clock step changed {mesh_id} beyond a source state machine")
    if report.get("changed_meshes") != len(changed):
        errors.append("DS fixed-clock changed-mesh count differs")
    return errors
