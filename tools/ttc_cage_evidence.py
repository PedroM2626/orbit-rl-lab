"""Verify the two fixed-clock DS proofs and retain unsuccessful search trials."""
import hashlib
import json
from pathlib import Path
import zipfile


def semantic(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    archive_path = root / report["source_archive"]
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS Cage source archive changed")
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS Cage archived input changed")
        for field, name in (("phase_search", "ttc-ds-cage-clock-phase-grid-20261124.json"), ("suffix_search", "ttc-ds-cage-flower-tail-grid-20261124.json")):
            if json.loads(archive.read("search/" + name)) != report[field]:
                errors.append("DS Cage search outcomes differ from archive")
        if len(report["accepted"]) != 2 or {r["clock"] for r in report["accepted"]} != {"slow", "fast"}:
            return [*errors, "DS Cage fixed-clock proofs incomplete"]
        for row in report["accepted"]:
            clock = row["clock"]
            record = json.loads(archive.read(row["sequence"]))
            if semantic(record) != row["sequence_semantic_sha256"] or semantic(json.loads((root / row["sequence"]).read_text(encoding="utf-8-sig"))) != row["sequence_semantic_sha256"]:
                errors.append("DS Cage canonical controls changed")
            proof = json.loads(archive.read(f"search/ttc-ds-cage-{clock}-independent-20261124.json"))["results"][0]
            if (row["independent_replay"] != proof or proof["successes"] != 8 or proof["episodes"] != 8
                or not proof["expected_steps_match"] or proof["native_sha256"] != report["native_sha256"]
                or record["variant"] != f"star_1_{clock}" or record["character"] != "luigi"
                or record["expected_power"] != "vanish" or record["hold"] != 1
                or record["required_collected"] != ["ds_ttc_power_flower_a0_t0_084"]
                or row["steps"] != record["steps"] or len(record["controls"]) != record["steps"]
                or any(not s["success"] or s["stars"] != 1 or s["steps"] != record["steps"] for s in proof["results"])):
                errors.append("DS Cage full-spawn replay contract mismatch")
    phase, suffix = report["phase_search"], report["suffix_search"]
    if (phase["cases"] != 42 or len(phase["results"]) != 42 or phase["successes"] != 0
        or any(r["success"] for r in phase["results"])
        or {(r["variant"], r["initial_wait_controls"]) for r in phase["results"]} != {(f"star_1_{clock}", offset) for clock in ("slow", "fast") for offset in range(0, 601, 30)}):
        errors.append("DS Cage failed phase grid incomplete")
    if (not report["complete"] or not suffix["complete"] or len(suffix["results"]) != 30
        or sum(r["success"] for r in suffix["results"]) != 9
        or {(r["clock"], r["mode"], r["offset"]) for r in suffix["results"]} != {(clock, mode, offset) for clock in ("slow", "fast") for mode in ("raw", "pd", "mpc") for offset in (0, -6, 6, -12, 12)}):
        errors.append("DS Cage complete suffix grid mismatch")
    return errors


def star5_errors(root, report):
    root = Path(root)
    errors = []
    archive_path = root / report["source_archive"]
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS star-ID 5 source archive changed")
    if not report["complete"] or len(report["accepted"]) != 3 or {r["clock"] for r in report["accepted"]} != {"stopped", "slow", "fast"}:
        return [*errors, "DS star-ID 5 fixed-clock proofs incomplete"]
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS star-ID 5 archived input changed")
        for row in report["accepted"]:
            record = json.loads(archive.read(row["sequence"]))
            current = json.loads((root / row["sequence"]).read_text(encoding="utf-8-sig"))
            proof, state = row["replay"], row["searched_terminal"]
            if (semantic(record) != row["sequence_semantic_sha256"] or semantic(current) != row["sequence_semantic_sha256"]
                or proof["sequence_semantic_sha256"] != row["sequence_semantic_sha256"]
                or proof["successes"] != proof["episodes"] or proof["episodes"] != 8
                or proof["native_sha256"] != report["native_sha256"] or not proof["expected_steps_match"]
                or record["variant"] != f"star_5_{row['clock']}" or record["character"] != "luigi"
                or record["steps"] != row["steps"] or len(record["controls"]) != row["steps"]
                or not state["success"] or state["stars"] != 1 or state["deaths"] != 0 or state["steps"] != row["steps"]
                or any(not s["success"] or s["stars"] != 1 or s["steps"] != row["steps"] for s in proof["results"])):
                errors.append("DS star-ID 5 canonical replay contract mismatch")
    return errors
