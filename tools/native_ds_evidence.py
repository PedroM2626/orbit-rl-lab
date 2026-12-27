"""Check the finite DS CLI sample without extrapolating a hardware speedup."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import zipfile

from evidence_archive import full_archive


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS CLI sample source archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("DS CLI sample archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS CLI archived input changed")
        rows = json.loads(archive.read("results/measurements.json"))
        if rows != report["measurements"]:
            errors.append("DS CLI raw measurements differ from the frozen sample")
        if hashlib.sha256(archive.read("inputs/ttc_ds_original.json")).hexdigest() != report["level_sha256"]:
            errors.append("DS CLI measured input fingerprint mismatch")
        for name, expected in report["rust_source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS CLI source snapshot mismatch")
    expected_scope = {"physics": True, "observations": True, "resets": True, "rendering": False,
                      "training": False, "loading": False, "full_course": False,
                      "hardware_isolated": False, "original_game_equivalence": False}
    expected_sampling = {"environments": 256, "measured_batch_steps": 128, "warmup_batch_steps": 20,
                         "seed": 1, "repetitions": 3, "rayon_threads": [1, 4], "physics_substeps_per_control": 4}
    if (not report["complete"] or report["scope"] != expected_scope or report["sampling"] != expected_sampling
            or report["cli_sha256"] != "fc3d83e32cae2d64f6576c9af1ecb778201000e827012389e35b3fb0091e3368"
            or not report["rust_source_not_newer_than_binary"]):
        errors.append("DS CLI build or measurement scope changed")
    if (len(rows) != 18 or {(r["repetition"], r["clock"], r["threads"]) for r in rows}
            != set(itertools.product(range(3), ("stopped", "slow", "fast"), (1, 4)))):
        return [*errors, "DS CLI complete repeated grid is missing"]
    for row in rows:
        m = row["measurement"]
        if (m["num_envs"] != 256 or m["batch_steps"] != 128 or m["transitions"] != 32768
                or m["threads"] != row["threads"] or m["variant"] != "star_4_" + row["clock"]
                or m["build"] != "release" or m["rendering"] is not False
                or not m["includes_observations"] or not m["includes_resets"]
                or not math.isfinite(m["seconds"]) or m["seconds"] <= 0
                or not math.isclose(m["transitions_per_second"], 32768 / m["seconds"], rel_tol=1e-12)
                or not math.isclose(m["physics_substeps_per_second"], 4 * m["transitions_per_second"], rel_tol=1e-12)):
            errors.append("DS CLI measured rate or workload mismatch")
    summaries = []
    for clock, threads in itertools.product(("stopped", "slow", "fast"), (1, 4)):
        rates = [r["measurement"]["transitions_per_second"] for r in rows if r["clock"] == clock and r["threads"] == threads]
        summaries.append({"clock": clock, "threads": threads, "median_transitions_per_second": statistics.median(rates),
                          "minimum": min(rates), "maximum": max(rates)})
    if summaries != report["summary"]:
        errors.append("DS CLI summary does not retain the measured repetitions")
    return errors
