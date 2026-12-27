"""Check fixed-clock DS red-coin proofs, retaining failed raw runtime cohorts."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from evidence_archive import full_archive
from ds_responses_evidence import level_before_responses


def evidence_errors(root, report):
    return _evidence_errors(root, report, clock="slow", steps=1207, msvc_successes=8)


def fast_evidence_errors(root, report):
    return _evidence_errors(root, report, clock="fast", steps=4315, msvc_successes=0)


def _evidence_errors(root, report, *, clock, steps, msvc_successes):
    root = Path(root)
    errors = []
    if (report["kind"] != "offline_native_reachability_not_learned_policy"
            or report["full_start"] is not True or report["original_game_equivalence"] is not False
            or report["entered_rl_training"] is not False or report["steps"] != steps
            or report["variant"] != f"star_6_{clock}" or report["fixed_recordings_added"] != 1):
        errors.append(f"DS {clock} red-coin evidence scope changed")
    level = root / "levels/ttc_ds_original.json"
    sequence_name = f"examples/sequences/ttc_ds_red_coins_{clock}.json"
    sequence = root / sequence_name
    level_data = json.loads(level.read_text(encoding="utf8"))
    record = json.loads(sequence.read_text(encoding="utf8"))
    # A later route (searched on the level with the measured responses) replaces the one this
    # proof was made for. The proof then stands for the archived route on the level it saw.
    with zipfile.ZipFile(full_archive(root, report["source_archive"])) as early:
        archived_early = json.loads(early.read("inputs/sequence.json"))
    superseded = archived_early["controls"] != record["controls"]
    level_data = level_before_responses(root, level_data)
    if superseded:
        record = {**archived_early, "level": "levels/ttc_ds_original.json"}
    required = {c["id"] for c in level_data["collectibles"] if c["kind"] == "red_coin"} | {"ds_ttc_star_6_a0_t1_019"}
    if (record["level"] != "levels/ttc_ds_original.json"
            or record["variant"] != f"star_6_{clock}" or record["steps"] != steps or record["hold"] != 1
            or record["expected_red_coins"] != 8 or record["expected_health"] != 8 or record["expected_deaths"] != 0
            or set(record["required_collected"]) != required or len(record["controls"]) != steps):
        errors.append(f"DS {clock} red-coin unchanged level or control fingerprint changed")
    rows = report["raw_replays"]
    expected_native = {"ff050192dcfce980c038e9baaf765ea0a41c01ac05bca45063f0ca34e2766b21",
        "540f1e48fbafe3aa1b57087678a3aa6ed43acd5effa4bd1519d97479f1852a8e"}
    if len(rows) != 2 or {r["native_sha256"] for r in rows} != expected_native:
        errors.append(f"DS {clock} red-coin two native runtime cohorts were filtered")
    for row in rows:
        expected_successes = msvc_successes if row["native_sha256"].startswith("540f1e48") else 8
        if (row["episodes"] != 8 or row["successes"] != expected_successes or row["expected_steps_match"] is not True
                or row["sequence_sha256"] != report["sequence_sha256"] or row["level_sha256"] != report["level_sha256"]
                or [r["seed"] for r in row["results"]] != list(range(8))
                or len(row["full_native_states"]) != 8):
            errors.append(f"DS {clock} red-coin complete eight-seed cohort changed")
        for state in row["full_native_states"]:
            if (state["steps"] != steps or state["health"] != 8 or state["deaths"] != 0
                    or bool(state["success"]) != bool(expected_successes)
                    or expected_successes and (not state["terminated"] or state["truncated"]
                        or state["red_coins"] != 8 or state["stars"] != 1 or not required <= set(state["collected"]))):
                errors.append(f"DS {clock} red-coin actual terminal state does not collect all coins and the star safely")
    course = json.loads((root / "benchmarks/course_sequences.json").read_text(encoding="utf8"))
    matches = [r for r in course["results"] if r["sequence"] == sequence_name]
    archive_path = full_archive(root, report["source_archive"])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append(f"DS {clock} red-coin frozen archive changed")
    with zipfile.ZipFile(archive_path) as archive:
        # Git may convert CRLF/LF on another computer. Current JSON must match
        # the archived values; raw hashes still identify the actual replay input.
        original_level = archive.read("inputs/level.json")
        original_sequence = archive.read("inputs/sequence.json")
        archived_record = json.loads(original_sequence)
        portable_record = dict(archived_record)
        # The original slow-clock proof embeds the recording machine's path.
        # Only the level locator changes in the portable recording and ledger.
        if clock == "slow":
            portable_record["level"] = "levels/ttc_ds_original.json"
        if (json.loads(original_level) != level_data or portable_record != record
                or hashlib.sha256(original_level).hexdigest() != report["level_sha256"]
                or hashlib.sha256(original_sequence).hexdigest() != report["sequence_sha256"]):
            errors.append(f"DS {clock} red-coin current level or controls differ from the archived input")
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append(f"DS {clock} red-coin frozen source inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"DS {clock} red-coin archived source/input changed")
        if json.loads(archive.read(f"raw/ds-redcoin-{clock}-eight-seed-raw-20261125.json"))["results"] != rows:
            errors.append(f"DS {clock} red-coin current summary differs from the original raw cohorts")
        ledger_row = None
        if rows:
            ledger_row = {k: v for k, v in rows[0].items() if k != "full_native_states"}
            if archived_record != portable_record:
                portable_bytes = sequence.read_bytes().replace(b"\r\n", b"\n")
                ledger_row["sequence_sha256"] = hashlib.sha256(portable_bytes).hexdigest()
                ledger_row["sequence_semantic_sha256"] = hashlib.sha256(
                    json.dumps(portable_record, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
        if not superseded and (len(matches) != 1 or matches[0] != ledger_row):
            errors.append(f"DS {clock} red-coin canonical ledger differs from raw replay")
        if clock == "fast":
            feedback = report["feedback_replays"]
            if json.loads(archive.read("raw/ds-fast-red-feedback-captured-20261125.json"))["results"] != feedback:
                errors.append("DS fast red-coin feedback differs from the captured controls")
            if len(feedback) != 2 or {r["native_sha256"] for r in feedback} != expected_native:
                errors.append("DS fast red-coin feedback runtime cohorts were filtered")
            for row in feedback:
                if (row["episodes"] != 8 or row["successes"] != 8 or row["controlled_restore_calls"] != 0
                        or len(row["states"]) != 8 or row["minimum_health_per_episode"] != [8] * 8
                        or not steps - 90 <= row["steps"] <= steps + 90
                        or len(row["controls"]) != row["steps"]):
                    errors.append("DS fast red-coin input-only feedback contract changed")
                for state in row["states"]:
                    if (not state["success"] or not state["terminated"] or state["truncated"]
                            or state["red_coins"] != 8 or state["stars"] != 1 or state["health"] != 8
                            or state["deaths"] != 0 or not required <= set(state["collected"])):
                        errors.append("DS fast red-coin feedback did not finish the actual mission safely")
    if superseded:
        return errors
    trace = root / f"examples/sequences/ttc_ds_red_coins_{clock}.npz"
    if hashlib.sha256(trace.read_bytes()).hexdigest() != report["trace_sha256"]:
        errors.append(f"DS {clock} red-coin feedback trace changed")
    with np.load(trace) as data:
        metadata = json.loads(str(data["metadata"]))
        if (metadata["sequence_sha256"] != report["sequence_sha256"]
                or metadata["level_sha256"] != report["level_sha256"]
                or len(data["controls"]) != steps or len(data["observations"]) != steps + 1
                or not np.allclose(data["observations"][0, :3] * 50, level_data["spawn"]["position"], atol=1e-5)):
            errors.append(f"DS {clock} red-coin trace does not start at the original spawn")
    return errors
