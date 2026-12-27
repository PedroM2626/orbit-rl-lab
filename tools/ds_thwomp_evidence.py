"""Offline integrity and scope checks for the DS Thwomp's nominal adapter."""
import copy
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from ds_responses_evidence import level_before_responses
from sm64ds_thwomp import SOURCE


def archived_levels(root, report):
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        raise ValueError("DS Thwomp source archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            raise ValueError("DS Thwomp archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("DS Thwomp archived input changed")
        return (json.loads(archive.read("inputs/level-before.json")),
                json.loads(archive.read("inputs/level-after.json")))


def prior_level_is_current_reference(root, previous):
    """Keep earlier timer evidence frozen across this separately checked port."""
    path = Path(root) / "benchmarks/ds_thwomp_20261124.json"
    if not path.is_file():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    before, after = archived_levels(root, report)
    current = level_before_responses(root, json.loads((Path(root) / "levels/ttc_ds_original.json").read_text(encoding="utf-8")))
    return previous == before and current == after


# What a replay row says about the level and the build it ran on.
BUILD_FIELDS = ("level_sha256", "level_semantic_sha256", "native_library", "native_sha256")


def replays_stand(root, rows, current_rows):
    """The archived rows, or their repeat on the level with the measured responses."""
    if rows == current_rows:
        return True
    level = json.loads((Path(root) / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if level_before_responses(root, level) == level or len(rows) != len(current_rows):
        return False
    for old, new in zip(rows, current_rows):
        if old["sequence"] != new["sequence"] or new["successes"] != new["episodes"] or not new["expected_steps_match"]:
            return False
        if old["sequence_sha256"] == new["sequence_sha256"]:
            # The same route on the same movement: the same replay, on another build.
            keep = lambda row: {k: v for k, v in row.items() if k not in BUILD_FIELDS}
            if keep(old) != keep(new):
                return False
    return True


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    before, after = archived_levels(root, report)
    current = level_before_responses(root, json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8")))
    if after != current:
        errors.append("DS Thwomp current import differs from the verified one")
    if (report["primary_source"] != SOURCE or not report["complete"]
            or report["original_game_equivalence"] is not False
            or report["training_data"] is not False
            or report["nominal_untriggered_only"] is not True):
        errors.append("DS Thwomp source or bounded scope changed")
    old, new = copy.deepcopy(before), copy.deepcopy(after)
    old_actor = [e for e in old["enemies"] if e["kind"] == "thwomp"]
    new_actor = [m for m in new["meshes"] if m.get("motion", {}).get("ds_thwomp")]
    if len(old_actor) != 1 or len(new_actor) != 1 or old_actor[0]["id"] != new_actor[0]["id"]:
        return [*errors, "DS Thwomp must replace exactly one stationary marker"]
    actor = new_actor[0]
    spec = actor["motion"]["ds_thwomp"]
    if (len(actor["triangles"]) != 44 or spec != {"unit_scale": .01, "ground_y": 58.6,
                                                "rise_y": 62.6, "texture_frames": 5}
            or actor["source"]["collision_load_scale"] != 0x199 / 4096
            or actor["source"]["source_contract"] != SOURCE):
        errors.append("DS Thwomp owned-ROM geometry or timing contract changed")
    old["enemies"].remove(old_actor[0])
    new["meshes"].remove(actor)
    # Only this actor's import record, asset manifest and limitations/counts change.
    for level in (old, new):
        data = level["metadata"]["original_level_data"]
        data.pop("thwomp_assets", None)
        meta = level["metadata"]
        meta["limitations"] = [s for s in meta["limitations"] if not (s.startswith("Enemies are stationary;") or s.startswith("Goombas/Bob-omb remain stationary."))]
        imp = meta["import_report"]
        imp["mapped_records"] = [r for r in imp["mapped_records"] if r.get("internal_name") != "DOSUN"]
        imp["counts"].pop("thwomp_meshes", None)
        imp["counts"]["enemies"] = len(level["enemies"])
    if old != new:
        errors.append("DS Thwomp port includes unrelated level/physics/goal changes")
    cycle = report["native_cycle_check"]
    with zipfile.ZipFile(full_archive(root, report["source_archive"])) as archive:
        measured = json.loads(archive.read("results/native-cycle.json"))
        frozen_replays = json.loads(archive.read("results/ds-raw-replays.json"))
    samples = measured["rows"]
    if (measured["summary"] != cycle or len(samples) != 7200
            or [(r["control"], r["seed"]) for r in samples] != [(f, s) for f in range(1, 901) for s in range(8)]
            or any(r["native"] != r["reference"] or r["native_rng"] != r["reference_rng"]
                   or abs(r["native_y"] - (58.6 + r["native"]["height_fixed"] / 4096 * .01)) >= 1e-5
                   for r in samples)):
        errors.append("DS Thwomp archived state comparisons do not match the finite grid")
    if (cycle["seeds"] != list(range(8)) or cycle["controls_per_seed"] != 900
            or cycle["comparisons"] != 7200 or not cycle["all_states_match"]
            or cycle["visited_states"] != list(range(5))
            or cycle["native_sha256"] != report["native_sha256"]):
        errors.append("DS Thwomp complete nominal cycle check is missing")
    rows = report["ds_raw_replays"]["results"]
    current = json.loads((root / "benchmarks/course_sequences.json").read_text(encoding="utf-8"))
    # This frozen adapter study checked thirteen named recordings. Later proofs
    # have their own evidence; appending one must not invalidate that cohort.
    recorded_names = {r["sequence"] for r in rows}
    current_rows = [r for r in current["results"]
                    if r["level"] == "levels/ttc_ds_original.json" and r["sequence"] in recorded_names]
    if frozen_replays != report["ds_raw_replays"] or not replays_stand(root, rows, current_rows):
        errors.append("DS Thwomp current canonical replays differ from the archived checks")
    if (len(rows) != 13 or len({r["sequence"] for r in rows}) != 13
            or any(r["episodes"] != 8 or r["successes"] != 8 or not r["expected_steps_match"]
                   or r["native_sha256"] != report["native_sha256"] for r in rows)):
        errors.append("DS Thwomp existing full-spawn regression is incomplete")
    return errors
