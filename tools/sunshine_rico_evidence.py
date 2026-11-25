"""Check the finite Rico Ex0 pure-RL pilot without rerunning private models."""
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import zipfile


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("weights", "target", "policy", "action_noise"))
        groups.setdefault(key, []).append(row)
    return [
        {**dict(zip(("weights", "target", "policy", "action_noise"), key)),
         "cells": len(cells), "episodes": sum(r["episodes"] for r in cells),
         "successes": sum(r["successes"] for r in cells),
         "clean_successes": sum(r["clean_successes"] for r in cells),
         "externally_capped": sum(r["externally_capped"] for r in cells),
         "mean_steps": sum(s["steps"] for r in cells for s in r["results"]) / sum(r["episodes"] for r in cells)}
        for key, cells in sorted(groups.items())
    ]


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    path = root / report["source_archive"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Rico PPO source archive changed")
    protocol = report["protocol"]
    if (not report["complete"] or report["original_game_equivalence"] is not False
            or report["long_course_solution"] is not False or report["demonstrations"] is not False
            or protocol["training_seeds"] != [0, 1, 2] or protocol["transitions_per_run"] != 524288
            or protocol["algorithm"] != "ppo" or protocol["observation"] != "vector"
            or protocol["canonical_level"] != "levels/sms_rico_ex0_original.json" or protocol["variant"] != "main"
            or protocol["actions"] != "compact21" or protocol["start_fraction"] != 1.0
            or protocol["archive_starts"] is not False or protocol["demonstrations"] is not False
            or protocol["checkpoint_selection"] != "all_final_checkpoints_only_no_best_run_selection"
            or protocol["evaluation"] != {
                "targets": ["frozen_task", "canonical_original"], "policy_modes": ["greedy", "sampled"],
                "seeds": [100, 1000, 10000], "action_noise": [0, .01, .05, .1], "episodes_per_cell": 16,
                "external_control_cap": 1800, "baseline": "same_untrained_initial_weights_on_canonical_original"}):
        return [*errors, "Rico PPO finite protocol or scope changed"]
    runs = {r["training_seed"]: r for r in report["runs"]}
    if len(report["runs"]) != 3 or set(runs) != {0, 1, 2}:
        return [*errors, "Rico PPO training seeds were filtered"]
    rows = report["results"]
    expected = {(train, weights, target, policy, seed, noise)
                for train, policy, seed, noise in itertools.product((0, 1, 2), ("greedy", "sampled"), (100, 1000, 10000), (0, .01, .05, .1))
                for weights, targets in (("trained_final", ("frozen_task", "canonical_original")), ("untrained_initial", ("canonical_original",)))
                for target in targets}
    keys = [tuple(row[k] for k in ("training_seed", "weights", "target", "policy", "seed", "action_noise")) for row in rows]
    if len(keys) != 216 or set(keys) != expected or report["cells"] != 216 or report["episodes"] != 3456:
        return [*errors, "Rico PPO complete final-policy/baseline grid changed"]
    if report["summary"] != summarize(rows):
        errors.append("Rico PPO summary differs from its episode rows")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("Rico PPO archive inventory changed")
        for name, expected_hash in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected_hash:
                errors.append("Rico PPO archived input changed")
        if json.loads(archive.read("protocol.json")) != protocol:
            errors.append("Rico PPO protocol differs from the frozen declaration")
        for name, expected_hash in protocol["source_sha256"].items():
            if hashlib.sha256(archive.read("source/" + name)).hexdigest() != expected_hash:
                errors.append("Rico PPO frozen training source changed")
        grid = json.loads(archive.read("results/frozen-policy-grid.json"))
        if not grid["complete"] or grid["results"] != rows:
            errors.append("Rico PPO raw grid or failed evaluations were filtered")
        if grid["protocol_sha256"] != hashlib.sha256(archive.read("protocol.json")).hexdigest():
            errors.append("Rico PPO evaluated a different declared protocol")
        declaration = json.loads(archive.read("evaluation-source-declaration.json"))
        evaluator_hash = hashlib.sha256(archive.read("helpers/evaluate_sunshine_rico_ppo_20261125.py")).hexdigest()
        if grid["evaluator_sha256"] != evaluator_hash or declaration["sha256"] != evaluator_hash:
            errors.append("Rico PPO frozen evaluator source changed")
        original = json.loads(archive.read("inputs/canonical-original.json"))
        if (original != json.loads((root / protocol["canonical_level"]).read_text(encoding="utf-8"))
                or original["max_steps"] != 18000
                or hashlib.sha256(archive.read("inputs/canonical-original.json")).hexdigest() != protocol["canonical_level_sha256"]):
            errors.append("Rico PPO canonical input is stale")
        equivalence = json.loads(archive.read("results/input-equivalence.json"))
        if (equivalence["maximum_absolute_difference"] != 0 or equivalence["observation_vectors_compared"] != 2064
                or equivalence["training_data"] is not False):
            errors.append("Rico PPO observation-equivalence probe changed")
        for train, run in runs.items():
            frozen_run = next(r for r in grid["runs"] if r["training_seed"] == train)
            if any(run[k] != frozen_run[k] for k in frozen_run):
                errors.append("Rico PPO checkpoint or initial-weight identities changed")
            prefix = "runs/" + run["name"] + "/"
            manifest = json.loads(archive.read(prefix + "manifest.json"))
            training = json.loads(archive.read(prefix + "training_summary.json"))
            frozen = json.loads(archive.read(prefix + "level.json"))
            physical = copy.deepcopy(frozen)
            selected = next(v for v in physical["variants"] if v["id"] == "main")
            selected.pop("reward")
            if physical != original or original.get("waypoints") or original.get("checkpoints"):
                errors.append("Rico PPO changed physics/spawn/goal or introduced navigation data")
            if manifest != run["manifest"] or training != run["training_summary"]:
                errors.append("Rico PPO archived training metadata changed")
            if (manifest["seed"] != train or manifest["pure_reinforcement_learning"] is not True
                    or manifest["demonstrations"] is not False or manifest["requested_transitions"] != 524288
                    or manifest["native_library_sha256"] != protocol["native_sha256"]
                    or training["transitions"] != 524288 or training["stop_reason"] != "transition_budget"
                    or training["archive_episodes"] != 0 or training["archive_successes"] != 0
                    or training["archive_cells"] != 0 or manifest["task_signature"]["task"]["start_fraction"] != 1.0):
                errors.append("Rico PPO training budget or full-spawn contract changed")
        for row in rows:
            run = runs[row["training_seed"]]
            states = row["results"]
            expected_checkpoint = run["checkpoint_sha256"] if row["weights"] == "trained_final" else run["baseline_checkpoint_sha256"]
            expected_weights = run["trained_weights_sha256"] if row["weights"] == "trained_final" else run["untrained_weights_sha256"]
            level_hash = protocol["canonical_level_sha256"] if row["target"] == "canonical_original" else run["manifest"]["task_signature"]["level_sha256"]
            if (row["episodes"] != 16 or len(states) != 16 or row["cap"] != 1800
                    or row["start"] != "full_spawn" or row["archive_used"] is not False
                    or row["checkpoint_sha256"] != expected_checkpoint or row["weights_sha256"] != expected_weights
                    or row["level_sha256"] != level_hash
                    or row["native_sha256"] != protocol["native_sha256"]
                    or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
                    or len(row["initial_positions"]) != 16
                    or any(math.dist(p, original["spawn"]["position"]) > 1e-4 for p in row["initial_positions"])
                    or row["successes"] != sum(s["success"] for s in states)
                    or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
                    or row["externally_capped"] != sum(s["externally_capped"] for s in states)
                    or any(not 0 < s["steps"] <= 1800 or s["success"] and (
                        "shine_6603" not in s["collected"] or s["stars"] < 1 or s["health"] <= 0
                        or not s["terminated"] or s["externally_capped"]) for s in states)):
                errors.append("Rico PPO raw full-start episode contract changed")
    return errors
