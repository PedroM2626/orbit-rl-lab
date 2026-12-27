"""Check the saved source-based rail adapter evidence without rerunning it."""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Electric-rail source archive changed")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            errors.append("Electric-rail source archive is corrupt")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Electric-rail archived input changed: {name}")
        probe = json.loads(archive.read("evidence/probe.json"))
        imports = json.loads(archive.read("evidence/owned-reimports.json"))
        for row in probe["results"]:
            if hashlib.sha256(archive.read(f"fixtures/{row['case']}.json")).hexdigest() != row["fixture_sha256"]:
                errors.append("Electric-rail probe fixture fingerprint mismatch")
        if probe != report["native_probe"] or imports != report["owned_reimports"]:
            errors.append("Electric-rail records no longer match their archive")
        accepted = 0
        native_hashes = set()
        for name in ("course_sequences", "ttc_random_clock_plans", "nonterminal_collections"):
            replay = json.loads(archive.read(f"evidence/{name}.json"))
            for row in replay["results"]:
                count = row.get("accepted_episodes", row.get("successes"))
                if count != row["episodes"]:
                    errors.append("Electric-rail archived replay failed")
                accepted += count
                native_hashes.add(row["native_sha256"])
        if accepted != 240 or native_hashes != {report["native_sha256"]}:
            errors.append("Electric-rail archived replay totals or library mismatch")
    rows = {row["case"]: row for row in report["native_probe"]["results"]}
    if not report.get("complete") or len(rows) != 2 or set(rows) != {"frozen_origin", "fixed_posts_after_switch"}:
        return [*errors, "Electric-rail regression cases are incomplete"]
    if (report["native_sha256"] != report["native_probe"]["after_native_sha256"]
        or report["native_probe"]["before_native_sha256"] == report["native_sha256"]
        or any(not row[tag]["snapshot_restore_and_replay_match"] for row in rows.values() for tag in ("before", "after"))):
        errors.append("Electric-rail native/snapshot provenance mismatch")
    posts = rows["fixed_posts_after_switch"]
    if posts["before"]["after_controls"]["health"] != 8 or posts["after"]["after_controls"]["health"] != 6:
        errors.append("Electric-rail fixed-post damage regression mismatch")
    frozen = rows["frozen_origin"]
    for tag, expected in (("before", [-4, 1.45, 0]), ("after", [-3, 0.45, 0])):
        start = frozen[tag]["initial"]["hazard_segments"]["rail"][2]["start"]
        if any(abs(a - b) > 1e-6 for a, b in zip(start, expected)) or len(start) != 3:
            errors.append("Electric-rail initial gravity did not freeze at its origin")
    imports = report["owned_reimports"]
    if len(imports["scenes"]) != 5 or not imports["frozen_gravity_import_failed_before_passed_after"] or any(not row["old_and_new_imports_identical"] for row in imports["scenes"]):
        errors.append("Electric-rail owned-disc importer comparison mismatch")
    if report["canonical_replays"]["accepted_episodes"] != 240 or report["canonical_replays"]["native_sha256"] != report["native_sha256"]:
        errors.append("Electric-rail canonical replays are incomplete")
    return errors
