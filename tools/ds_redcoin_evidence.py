"""Check the slow-clock DS red-coin completion and its full-start native evidence."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    if (report["kind"] != "offline_native_reachability_not_learned_policy"
            or report["full_start"] is not True or report["original_game_equivalence"] is not False
            or report["entered_rl_training"] is not False or report["steps"] != 1207
            or report["variant"] != "star_6_slow" or report["fixed_recordings_added"] != 1):
        errors.append("DS slow red-coin evidence scope changed")
    level = root / "levels/ttc_ds_original.json"
    sequence = root / "examples/sequences/ttc_ds_red_coins_slow.json"
    level_data = json.loads(level.read_text(encoding="utf8"))
    record = json.loads(sequence.read_text(encoding="utf8"))
    required = {c["id"] for c in level_data["collectibles"] if c["kind"] == "red_coin"} | {"ds_ttc_star_6_a0_t1_019"}
    if (record["variant"] != "star_6_slow" or record["steps"] != 1207 or record["hold"] != 1
            or record["expected_red_coins"] != 8 or record["expected_health"] != 8 or record["expected_deaths"] != 0
            or set(record["required_collected"]) != required or len(record["controls"]) != 1207):
        errors.append("DS slow red-coin unchanged level or control fingerprint changed")
    rows = report["raw_replays"]
    expected_native = {"ff050192dcfce980c038e9baaf765ea0a41c01ac05bca45063f0ca34e2766b21",
        "540f1e48fbafe3aa1b57087678a3aa6ed43acd5effa4bd1519d97479f1852a8e"}
    if len(rows) != 2 or {r["native_sha256"] for r in rows} != expected_native:
        errors.append("DS slow red-coin two native runtime cohorts were filtered")
    for row in rows:
        if (row["episodes"] != 8 or row["successes"] != 8 or row["expected_steps_match"] is not True
                or row["sequence_sha256"] != report["sequence_sha256"] or row["level_sha256"] != report["level_sha256"]
                or [r["seed"] for r in row["results"]] != list(range(8))
                or len(row["full_native_states"]) != 8):
            errors.append("DS slow red-coin complete eight-seed cohort changed")
        for state in row["full_native_states"]:
            if (not state["success"] or not state["terminated"] or state["truncated"]
                    or state["steps"] != 1207 or state["red_coins"] != 8 or state["health"] != 8
                    or state["deaths"] != 0 or state["stars"] != 1 or not required <= set(state["collected"])):
                errors.append("DS slow red-coin actual terminal state does not collect all coins and the star safely")
    course = json.loads((root / "benchmarks/course_sequences.json").read_text(encoding="utf8"))
    matches = [r for r in course["results"] if r["sequence"] == "examples/sequences/ttc_ds_red_coins_slow.json"]
    if len(matches) != 1 or not rows or matches[0] != {k: v for k, v in rows[0].items() if k != "full_native_states"}:
        errors.append("DS slow red-coin canonical ledger differs from raw replay")
    archive_path = root / report["source_archive"]
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS slow red-coin frozen archive changed")
    with zipfile.ZipFile(archive_path) as archive:
        # Git may convert CRLF/LF on another computer. Current JSON must match
        # the archived values; raw hashes still identify the actual replay input.
        original_level = archive.read("inputs/level.json")
        original_sequence = archive.read("inputs/sequence.json")
        if (json.loads(original_level) != level_data or json.loads(original_sequence) != record
                or hashlib.sha256(original_level).hexdigest() != report["level_sha256"]
                or hashlib.sha256(original_sequence).hexdigest() != report["sequence_sha256"]):
            errors.append("DS slow red-coin current level or controls differ from the archived input")
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("DS slow red-coin frozen source inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS slow red-coin archived source/input changed")
        if json.loads(archive.read("raw/ds-redcoin-slow-eight-seed-raw-20261125.json"))["results"] != rows:
            errors.append("DS slow red-coin current summary differs from the original raw cohorts")
    trace = root / "examples/sequences/ttc_ds_red_coins_slow.npz"
    if hashlib.sha256(trace.read_bytes()).hexdigest() != report["trace_sha256"]:
        errors.append("DS slow red-coin feedback trace changed")
    with np.load(trace) as data:
        metadata = json.loads(str(data["metadata"]))
        if (metadata["sequence_sha256"] != report["sequence_sha256"]
                or metadata["level_sha256"] != report["level_sha256"]
                or len(data["controls"]) != 1207 or len(data["observations"]) != 1208
                or not np.allclose(data["observations"][0, :3] * 50, level_data["spawn"]["position"], atol=1e-5)):
            errors.append("DS slow red-coin trace does not start at the original spawn")
    return errors
