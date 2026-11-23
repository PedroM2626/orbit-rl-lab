"""Check pilot reports and archived inputs without claiming to rerun training."""
import hashlib
import itertools
import json
from pathlib import Path
import zipfile


def tutorial_errors(root, report):
    root = Path(root)
    errors = []
    study = report["study"]
    source = root / report["source_archive"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Tutorial source archive fingerprint changed")
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            errors.append("Tutorial source archive is corrupt")
        for name, expected in study["source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Tutorial frozen source changed: {name}")
        original = json.loads(archive.read("inputs/tutorial-original.json"))
        if original != json.loads((root / "levels/tutorial.json").read_text(encoding="utf-8-sig")):
            errors.append("Tutorial original-level evidence is stale")
        derived = json.loads(archive.read("inputs/tutorial-without-waypoints.json"))
        if derived.get("waypoints") or any(v.get("spawn_waypoint") or v.get("reward", {}).get("route") for v in derived["variants"]):
            errors.append("Tutorial training input contains authored navigation")
    evaluation = report["original_level_evaluation"]
    rows = evaluation["results"]
    expected_cells = set(itertools.product(("main", "coin_route"), ("greedy", "sampled"), (0, 1, 2), (0.0, 0.05, 0.1)))
    cells = [(r["variant"], r["policy"], r["seed"], r["action_noise"]) for r in rows]
    if not report.get("complete") or not evaluation.get("complete") or len(cells) != 36 or set(cells) != expected_cells:
        errors.append("Tutorial original-level grid is incomplete")
        return errors
    if evaluation["native_sha256"] != report["native_sha256"] or evaluation["level_sha256"] != study["original_level_sha256"]:
        errors.append("Tutorial evaluation provenance mismatch")
    if evaluation["cells"] != len(rows) or evaluation["episodes"] != sum(r["episodes"] for r in rows) or evaluation["successes"] != sum(r["successes"] for r in rows):
        errors.append("Tutorial aggregate counts do not match its cells")
    runs = {r["variant"]: r for r in report["results"]}
    if len(report["results"]) != 2 or set(runs) != {"main", "coin_route"}:
        errors.append("Tutorial training runs are incomplete")
        return errors
    for variant, run in runs.items():
        manifest, summary = run["manifest"], run["training_summary"]
        config = manifest["task_signature"]["task"]
        if (summary["transitions"] != study["transitions_per_variant"] or summary["transitions"] != 1048576
            or not manifest["pure_reinforcement_learning"] or manifest["demonstrations"]
            or config["start_fraction"] != 1 or config["variant"] != variant
            or manifest["native_library_sha256"] != report["native_sha256"]
            or summary["evaluation"]["checkpoint_sha256"] != run["checkpoint_sha256"]):
            errors.append(f"Tutorial training provenance mismatch: {variant}")
        nominal = {r["policy"]: r for r in rows if r["variant"] == variant and r["seed"] == 0 and r["action_noise"] == 0}
        if len(run["original_nominal"]) != 2 or {item["policy"] for item in run["original_nominal"]} != {"greedy", "sampled"} or any(any(item[key] != nominal[item["policy"]][key] for key in ("episodes", "successes", "clean_successes", "mean_steps")) for item in run["original_nominal"]):
            errors.append(f"Tutorial nominal summary mismatch: {variant}")
    for row in rows:
        states = row["results"]
        if (row["episodes"] != 16 or len(states) != 16
            or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
            or row["successes"] != sum(s["success"] for s in states)
            or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
            or row["checkpoint_sha256"] != runs[row["variant"]]["checkpoint_sha256"]
            or row["level"] != "levels/tutorial.json" or row["archive_used"]
            or any(s["success"] and (s["stars"] < 1 or not s["terminated"] or s["health"] <= 0 or (row["variant"] == "coin_route" and s["coins"] < 10)) for s in states)):
            errors.append(f"Tutorial cell evidence mismatch: {row['variant']}:{row['policy']}:{row['seed']}:{row['action_noise']}")
    return errors
