"""Validate archived shrink evidence and the current imported tile settings."""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    source = full_archive(root, report["source_archive"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Collapse-shrink source archive changed")
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            errors.append("Collapse-shrink source archive is corrupt")
        for name, digest in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                errors.append(f"Collapse-shrink archived input changed: {name}")
        probe = json.loads(archive.read("evidence/probe.json"))
        updates = json.loads(archive.read("evidence/level-updates.json"))
        if probe != report["probe"] or updates != report["level_updates"]:
            errors.append("Collapse-shrink measurements no longer match their archive")
        accepted = 0
        for name in ("course_sequences", "ttc_random_clock_plans", "nonterminal_collections"):
            for row in json.loads(archive.read(f"evidence/{name}.json"))["results"]:
                count = row.get("accepted_episodes", row.get("successes"))
                if count != row["episodes"] or row["native_sha256"] != report["native_sha256"]:
                    errors.append("Collapse-shrink archived replay mismatch")
                accepted += count
        if accepted != 240:
            errors.append("Collapse-shrink archived replay grid is incomplete")
    cases = {row["case"]: row for row in report["probe"]["results"]}
    if not report.get("complete") or len(cases) != 2 or set(cases) != {"centre", "edge"}:
        return [*errors, "Collapse-shrink probe cases are incomplete"]
    if report["probe"]["after_native_sha256"] != report["native_sha256"]:
        errors.append("Collapse-shrink native provenance mismatch")
    for row in cases.values():
        for tag in ("before", "after"):
            if [s["control"] for s in row[tag]["samples"]] != [0, 30, 45, 75] or not row[tag]["snapshot_scale_and_state_restore_match"]:
                errors.append("Collapse-shrink phases or snapshot checks are incomplete")
        if any(s["render_mean_absolute_error"] >= 1 for s in row["after"]["samples"]):
            errors.append("Collapse-shrink native/Python render mismatch")
    if any([s["control"] for s in row[tag]["samples"]] != [0, 30, 45, 75] for row in cases.values() for tag in ("before", "after")):
        return errors
    if any(row["after"]["samples"][-1]["collapsed"] != ["tile"] for row in cases.values()):
        errors.append("Collapse-shrink disappearance regression mismatch")
    centre = cases["centre"]
    size = centre["after"]["samples"][1]["scale"]
    if abs(size[0]-.65) > .01 or size[1] != 1 or size[0] != size[2]:
        errors.append("Collapse-shrink local scale rule mismatch")
    if centre["after"]["samples"][1]["ranges"][0][1] != 10 or centre["before"]["samples"][1]["ranges"][0][1] >= 3:
        errors.append("Collapse-shrink ray geometry mismatch")
    if cases["edge"]["after"]["samples"][2]["position"][1] >= 0 or cases["edge"]["before"]["samples"][2]["position"][1] <= .4:
        errors.append("Collapse-shrink edge contact regression mismatch")
    if len(report["level_updates"]) != 2:
        errors.append("Collapse-shrink imported level set is incomplete")
    for row in report["level_updates"]:
        level = json.loads((root / "levels" / row["level"]).read_text(encoding="utf-8-sig"))
        meshes = [m for m in level["meshes"] if (m.get("collapse") or {}).get("source", {}).get("class") == "CollapsePlane"]
        if len(meshes) != 109 or row["meshes_updated"] != 109 or any(m["collapse"].get("shrink_to") != .3 for m in meshes) or row["maximum_initial_world_vertex_difference_m"] > 1e-8:
            errors.append("Collapse-shrink imported mesh settings are stale")
    return errors
