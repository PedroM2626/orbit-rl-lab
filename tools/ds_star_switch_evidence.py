"""Offline checks for source-derived nominal expiry and timed native proofs."""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


def semantic(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    archive_path = full_archive(root, report["source_archive"])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS switch-deadline source archive changed")
    if (report["primary_source"] != {"commit": "f7995e8211742ddb706266241a373e661ad4ada5", "path": "src/game/actors/d_a_obj_switch.cpp", "git_blob": "ee1df1be76c5b82afcfab066d66137c750007271"}
        or report["nominal_lifetime_steps"] != 300 or report["default_lifetime_steps"] != 400
        or report["control_hz"] != 30):
        errors.append("DS switch-deadline nominal source contract changed")
    if not report["complete"] or len(report["accepted"]) != 3 or {r["clock"] for r in report["accepted"]} != {"stopped", "slow", "fast"}:
        return [*errors, "DS timed switch-star proofs incomplete"]
    old_rows = report["untimed_inputs_on_timed_level"]
    if (len(old_rows) != 3 or {r["variant"] for r in old_rows} != {f"star_2_{c}" for c in ("stopped", "slow", "fast")}
        or any(r["successes"] != 0 or r["episodes"] != 8 or r["native_sha256"] != report["native_sha256"] for r in old_rows)):
        errors.append("DS old untimed inputs no longer preserve all timed failures")
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS switch-deadline archived input changed")
        before = json.loads(archive.read("inputs/untimed-level.json"))
        after = json.loads(archive.read("inputs/timed-level.json"))
        from ds_responses_evidence import level_before_responses
        if after != level_before_responses(root, json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf8"))):
            from ds_thwomp_evidence import prior_level_is_current_reference
            if not prior_level_is_current_reference(root, after):
                errors.append("DS switch-deadline current import is stale")
        star_before = next(c for c in before["collectibles"] if c["id"] == "ds_ttc_star_2_a0_t1_000")
        star_after = next(c for c in after["collectibles"] if c["id"] == star_before["id"])
        if star_before["spawn"].get("lifetime_steps", 0) != 0 or star_after["spawn"]["lifetime_steps"] != 300:
            errors.append("DS switch-star before/after lifetime mismatch")
        allowed = {"/collectibles/14/spawn/lifetime_steps", "/collectibles/14/source/note", "/switches/1/source/nominal_lifetime_frames", "/switches/1/source/timer_source"}
        if set(report["level_changes"]) != allowed:
            errors.append("DS switch-deadline includes unrelated level changes")
        for row in report["accepted"]:
            record = json.loads(archive.read(row["sequence"]))
            current = json.loads((root / row["sequence"]).read_text(encoding="utf8"))
            proof, state = row["replay"], row["searched_terminal"]
            from ds_fixed_clock_evidence import replaced_route
            if ((semantic(current) != row["sequence_semantic_sha256"] and not replaced_route(root, row["clock"], record, current))
                or semantic(record) != row["sequence_semantic_sha256"]
                or record["variant"] != f"star_2_{row['clock']}" or record["provenance"]["star_lifetime_steps"] != 300
                or record["required_activated_switches"] != ["ds_ttc_star_switch_a0_t0_083"]
                or record["steps"] != row["steps"] or len(record["controls"]) != row["steps"]
                or proof["episodes"] != 8 or proof["successes"] != 8 or not proof["expected_steps_match"]
                or proof["native_sha256"] != report["native_sha256"]
                or proof["sequence_semantic_sha256"] != row["sequence_semantic_sha256"]
                or not 0 < row["controls_after_switch"] < 300
                or row["steps"] - row["switch_activation_step"] != row["controls_after_switch"]
                or not state["success"] or state["stars"] != 1 or state["deaths"] != 0
                or "ds_ttc_star_switch_a0_t0_083" not in state["activated_switches"]
                or "ds_ttc_star_2_a0_t1_000" in state["expired_collectibles"]
                or any(not s["success"] or s["stars"] != 1 or s["steps"] != row["steps"] for s in proof["results"])):
                errors.append("DS timed native replay or activation contract mismatch")
    return errors
