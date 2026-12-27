"""Check pilot reports and archived inputs without claiming to rerun training."""
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


def tutorial_errors(root, report):
    root = Path(root)
    errors = []
    study = report["study"]
    source = full_archive(root, report["source_archive"])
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


def seed_summaries(rows):
    """Summarize every training seed without selecting a winning checkpoint."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("variant", "training_seed", "target_mode", "policy"))
        groups.setdefault(key, []).append(row)
    result = []
    for key, cells in sorted(groups.items()):
        nominal = next(row for row in cells if row["seed"] == 0 and row["action_noise"] == 0)
        result.append({
            **dict(zip(("variant", "training_seed", "target_mode", "policy"), key)),
            **{name: sum(row[name] for row in cells) for name in ("episodes", "successes", "clean_successes")},
            "nominal": {name: nominal[name] for name in ("episodes", "successes", "clean_successes", "mean_steps")},
        })
    return result


def seed_extension_errors(root, report):
    """Check final-checkpoint provenance, the full grid and all-seed summaries."""
    root = Path(root)
    errors = []
    prior_path = root / report["prior_goal_report"]
    prior = json.loads(prior_path.read_text(encoding="utf8"))
    prior_hash = hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf8")).hexdigest()
    if prior_hash != report["prior_goal_report_semantic_sha256"]:
        errors.append("Seed-extension prior goal report changed")
    old = json.loads((root / "benchmarks/tutorial_pure_rl_20261123.json").read_text(encoding="utf8"))
    protocol = report["protocol"]
    if (protocol["training_seeds"] != [1, 2] or protocol["prior_training_seed"] != 0
        or protocol["transitions_per_run"] != 1048576 or protocol["start_fraction"] != 1
        or protocol["original_level_sha256"] != prior["original_level_sha256"]
        or protocol["native_sha256"] != prior["native_sha256"]):
        errors.append("Seed-extension protocol differs from the fixed pilot")
    archive_path = full_archive(root, report["source_archive"])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Seed-extension source archive changed")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            errors.append("Seed-extension archive is corrupt")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Seed-extension archived input changed: {name}")
        if json.loads(archive.read("protocol.json")) != protocol:
            errors.append("Seed-extension protocol no longer matches its archive")
        if json.loads(archive.read("inputs/tutorial-original.json")) != json.loads((root / "levels/tutorial.json").read_text(encoding="utf-8-sig")):
            errors.append("Seed-extension original level is stale")
        for name, expected in protocol["source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("Seed-extension frozen source changed")
        for name, expected in old["study"]["source_sha256"].items():
            if protocol["source_sha256"].get(name) != expected:
                errors.append("Seed-extension trainer no longer matches seed zero")
        runs = {(r["variant"], r["training_seed"]): r for r in report["runs"]}
        if len(report["runs"]) != 4 or set(runs) != set(itertools.product(("main", "coin_route"), (1, 2))):
            return [*errors, "Seed-extension final checkpoints are incomplete"]
        old_runs = {r["variant"]: r for r in old["results"]}
        for (variant, seed), run in runs.items():
            prefix = f"runs/{variant}-seed-{seed}/"
            manifest, summary = run["manifest"], run["training_summary"]
            if json.loads(archive.read(prefix + "manifest.json")) != manifest or json.loads(archive.read(prefix + "training_summary.json")) != summary:
                errors.append("Seed-extension training records no longer match their archive")
            config = manifest["task_signature"]["task"]
            previous = old_runs[variant]["manifest"]
            if (manifest["seed"] != seed or config["seed"] != seed
                or {**config, "seed": 0} != previous["task_signature"]["task"]
                or manifest["learner"] != previous["learner"]
                or manifest["trainer_sha256"] != previous["trainer_sha256"]
                or manifest["collector_sha256"] != previous["collector_sha256"]
                or not manifest["pure_reinforcement_learning"] or manifest["demonstrations"]
                or manifest["native_library_sha256"] != protocol["native_sha256"]
                or summary["transitions"] != protocol["transitions_per_run"]
                or summary["archive_episodes"] != 0 or summary["archive_cells"] != 0
                or summary["stop_reason"] != "transition_budget"
                or summary["evaluation"]["checkpoint_sha256"] != run["checkpoint_sha256"]
                or hashlib.sha256(archive.read(prefix + "level.json")).hexdigest() != manifest["task_signature"]["level_sha256"]
                or manifest["task_signature"]["level_sha256"] != previous["task_signature"]["level_sha256"]):
                errors.append(f"Seed-extension training contract mismatch: {variant}:{seed}")
    rows = report["results"]
    keys = [tuple(r[k] for k in ("variant", "training_seed", "target_mode", "policy", "seed", "action_noise")) for r in rows]
    expected = set(itertools.product(("main", "coin_route"), (1, 2), ("native", "frozen_goal"), ("greedy", "sampled"), (0, 1, 2), (0.0, 0.05, 0.1)))
    if not report.get("complete") or len(keys) != 144 or set(keys) != expected:
        return [*errors, "Seed-extension evaluation grid is incomplete"]
    if report["cells"] != len(rows) or report["episodes"] != sum(r["episodes"] for r in rows):
        errors.append("Seed-extension aggregate counts mismatch")
    goals = {r["variant"]: r["goal_metres"] for r in prior["contracts"]}
    for row in rows:
        states = row["results"]
        if (row["episodes"] != 16 or len(states) != 16
            or row["checkpoint_sha256"] != runs[(row["variant"], row["training_seed"])]["checkpoint_sha256"]
            or row["goal_metres"] != goals[row["variant"]]
            or row["mean_steps"] != sum(s["steps"] for s in states) / 16
            or row["successes"] != sum(s["success"] for s in states)
            or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
            or row["externally_capped"] != sum(not (s["terminated"] or s["truncated"]) for s in states)
            or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
            or any(s["success"] and (s["stars"] < 1 or not s["terminated"] or s["health"] <= 0 or (row["variant"] == "coin_route" and s["coins"] < 10)) for s in states)):
            errors.append("Seed-extension cell counts, states or checkpoint mismatch")
    all_rows = [{**row, "training_seed": 0} for row in prior["results"]] + rows
    if report["combined_summary"] != seed_summaries(all_rows):
        errors.append("Seed-extension all-seed summary mismatch")
    return errors


def goal_contract_errors(root, report):
    """Validate the paired observation probe and its unchanged raw baseline."""
    root = Path(root)
    errors = []
    source = full_archive(root, report["source_archive"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Goal-contract source archive fingerprint changed")
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            errors.append("Goal-contract source archive is corrupt")
        for name, expected in report["source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Goal-contract source changed: {name}")
        original = json.loads(archive.read("inputs/tutorial-original.json"))
        if original != json.loads((root / "levels/tutorial.json").read_text(encoding="utf-8-sig")):
            errors.append("Goal-contract original level is stale")
        for contract in report["contracts"]:
            frozen = archive.read(f"inputs/{contract['variant']}-frozen.json")
            if hashlib.sha256(frozen).hexdigest() != contract["frozen_input_sha256"]:
                errors.append("Goal-contract frozen input fingerprint changed")
            document = json.loads(frozen)
            target = next(c for c in document["collectibles"] if c["id"] == contract["goal_id"])
            if target["position"] != contract["goal_metres"] or target.get("spawn") or document.get("waypoints"):
                errors.append("Goal-contract static training goal does not match")
    previous = json.loads((root / "benchmarks/tutorial_pure_rl_20261123.json").read_text(encoding="utf8"))
    baseline = {(r["variant"], r["policy"], r["seed"], r["action_noise"]): r for r in previous["original_level_evaluation"]["results"]}
    checkpoints = {r["variant"]: r["checkpoint_sha256"] for r in previous["results"]}
    goals = {r["variant"]: r["goal_metres"] for r in report["contracts"]}
    rows = report["results"]
    expected = set(itertools.product(("main", "coin_route"), ("native", "frozen_goal"), ("greedy", "sampled"), (0, 1, 2), (0.0, 0.05, 0.1)))
    keys = [(r["variant"], r["target_mode"], r["policy"], r["seed"], r["action_noise"]) for r in rows]
    if not report.get("complete") or report.get("training_performed") is not False or len(keys) != 72 or set(keys) != expected:
        return [*errors, "Goal-contract paired grid is incomplete or retrained"]
    if report["cells"] != len(rows) or report["episodes"] != sum(r["episodes"] for r in rows) or report["native_sha256"] != previous["native_sha256"] or report["original_level_sha256"] != previous["original_level_evaluation"]["level_sha256"]:
        errors.append("Goal-contract aggregate or native provenance mismatch")
    for row in rows:
        states = row["results"]
        if (row["episodes"] != 16 or len(states) != 16
            or row["checkpoint_sha256"] != checkpoints[row["variant"]]
            or row["goal_metres"] != goals[row["variant"]]
            or row["mean_steps"] != sum(s["steps"] for s in states) / 16
            or row["successes"] != sum(s["success"] for s in states)
            or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
            or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
            or any(s["success"] and (s["stars"] < 1 or not s["terminated"] or s["health"] <= 0 or (row["variant"] == "coin_route" and s["coins"] < 10)) for s in states)):
            errors.append("Goal-contract cell counts or checkpoint mismatch")
        if row["target_mode"] == "native":
            old = baseline[(row["variant"], row["policy"], row["seed"], row["action_noise"])]
            if any(row[k] != old[k] for k in ("action_sha256", "results", "successes", "clean_successes", "mean_steps")):
                errors.append("Goal-contract raw baseline no longer matches previous actions/states")
    return errors
