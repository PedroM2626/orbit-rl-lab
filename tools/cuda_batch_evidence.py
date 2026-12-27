"""Check archived fixed-scene CUDA measurements without requiring a GPU."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

from evidence_archive import full_archive


def evidence_errors(root, report):
    errors = []
    archive_path = full_archive(root, report["source_archive"])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("CUDA batch source archive changed")
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("CUDA batch archived input changed")
        base = {k: v for k, v in report.items() if k not in ("source_archive", "source_archive_sha256", "archive_sha256", "archive_input_paths")}
        if json.loads(archive.read("measurement.json")) != base:
            errors.append("CUDA batch measurements differ from their archive")
        for name, expected in report["input_sha256"].items():
            if hashlib.sha256(archive.read(report["archive_input_paths"][name])).hexdigest() != expected:
                errors.append("CUDA batch measured source fingerprint mismatch")
    methods = {"serial_full_frame_numpy", "batch_full_frame_numpy", "serial_raster_numpy", "batch_raster_numpy", "batch_raster_device"}
    if (report["kind"] != "fixed_scene_cuda_batch_render_comparison"
        or report["repeats"] != 3 or len(report["results"]) != 3
        or {r["batch"] for r in report["results"]} != {1, 4, 16}):
        errors.append("CUDA batch fixed measurement coverage changed")
    for row in report["results"]:
        if set(row["measurements"]) != methods or set(row["parity"]) != methods:
            errors.append("CUDA batch comparison paths incomplete")
        for method, samples in row["measurements"].items():
            if len(samples) != 3 or {s["repetition"] for s in samples} != {0, 1, 2}:
                errors.append("CUDA batch repeat coverage changed")
            if any(not math.isfinite(s["seconds"]) or s["seconds"] <= 0 or not math.isclose(s["frames_per_second"], row["batch"] / s["seconds"], rel_tol=1e-12) for s in samples):
                errors.append("CUDA batch sample duration/rate invalid")
            seconds = [s["seconds"] for s in samples]
            if seconds and statistics.median(seconds) > 0 and not math.isclose(row["median_frames_per_second"][method], row["batch"] / statistics.median(seconds), rel_tol=1e-12):
                errors.append("CUDA batch derived median differs from samples")
        if any(p["maximum_channel_error"] > 1 or p["mean_absolute_channel_error"] < 0 for p in row["parity"].values()):
            errors.append("CUDA batch image comparison exceeded its tolerance")
    return errors
