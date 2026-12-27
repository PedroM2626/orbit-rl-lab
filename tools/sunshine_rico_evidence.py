"""Check the finite Rico Ex0 pure-RL pilot without rerunning private models."""
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from rico_rotation_evidence import level_errors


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
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Rico RL source archive changed")
    protocol = report["protocol"]
    algorithm = protocol["algorithm"]
    modes = ["greedy", "sampled"] if algorithm == "ppo" else ["greedy"]
    total_cells = 216 if algorithm == "ppo" else 108
    if (not report["complete"] or report["original_game_equivalence"] is not False
            or report["long_course_solution"] is not False or report["demonstrations"] is not False
            or protocol["training_seeds"] != [0, 1, 2] or protocol["transitions_per_run"] != 524288
            or algorithm not in ("ppo", "btr") or protocol["observation"] != "vector"
            or protocol["canonical_level"] != "levels/sms_rico_ex0_original.json" or protocol["variant"] != "main"
            or protocol["actions"] != "compact21" or protocol["start_fraction"] != 1.0
            or protocol["archive_starts"] is not False or protocol["demonstrations"] is not False
            or protocol["checkpoint_selection"] != "all_final_checkpoints_only_no_best_run_selection"
            or protocol["evaluation"] != {
                "targets": ["frozen_task", "canonical_original"], "policy_modes": modes,
                "seeds": [100, 1000, 10000], "action_noise": [0, .01, .05, .1], "episodes_per_cell": 16,
                "external_control_cap": 1800, "baseline": "same_untrained_initial_weights_on_canonical_original"}):
        return [*errors, "Rico RL finite protocol or scope changed"]
    runs = {r["training_seed"]: r for r in report["runs"]}
    if len(report["runs"]) != 3 or set(runs) != {0, 1, 2}:
        return [*errors, "Rico RL training seeds were filtered"]
    rows = report["results"]
    expected = {(train, weights, target, policy, seed, noise)
                for train, policy, seed, noise in itertools.product((0, 1, 2), modes, (100, 1000, 10000), (0, .01, .05, .1))
                for weights, targets in (("trained_final", ("frozen_task", "canonical_original")), ("untrained_initial", ("canonical_original",)))
                for target in targets}
    keys = [tuple(row[k] for k in ("training_seed", "weights", "target", "policy", "seed", "action_noise")) for row in rows]
    if len(keys) != total_cells or set(keys) != expected or report["cells"] != total_cells or report["episodes"] != total_cells * 16:
        return [*errors, "Rico RL complete final-policy/baseline grid changed"]
    if report["summary"] != summarize(rows):
        errors.append("Rico RL summary differs from its episode rows")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("Rico RL archive inventory changed")
        for name, expected_hash in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected_hash:
                errors.append("Rico RL archived input changed")
        if json.loads(archive.read("protocol.json")) != protocol:
            errors.append("Rico RL protocol differs from the frozen declaration")
        for name, expected_hash in protocol["source_sha256"].items():
            if hashlib.sha256(archive.read("source/" + name)).hexdigest() != expected_hash:
                errors.append("Rico RL frozen training source changed")
        grid = json.loads(archive.read("results/frozen-policy-grid.json"))
        if not grid["complete"] or grid["results"] != rows:
            errors.append("Rico RL raw grid or failed evaluations were filtered")
        if grid["protocol_sha256"] != hashlib.sha256(archive.read("protocol.json")).hexdigest():
            errors.append("Rico RL evaluated a different declared protocol")
        declaration = json.loads(archive.read("evaluation-source-declaration.json"))
        evaluator_hash = hashlib.sha256(archive.read(f"helpers/evaluate_sunshine_rico_{algorithm}_20261125.py")).hexdigest()
        if grid["evaluator_sha256"] != evaluator_hash or declaration["sha256"] != evaluator_hash:
            errors.append("Rico RL frozen evaluator source changed")
        if algorithm == "btr":
            prior = archive.read("inputs/prior-ppo-report.json")
            if (hashlib.sha256(prior).hexdigest() != protocol["prior_ppo_report_sha256"]
                    or json.loads(prior) != json.loads((root / "benchmarks/sunshine_rico_pure_rl_20261125.json").read_text(encoding="utf-8"))
                    or protocol["replay_ratio"] != 4 or protocol["quantiles"] != 8
                    or protocol["learning_starts"] != 2048 or protocol["n_step"] != 3
                    or protocol["epsilon_decay"] != 300000):
                errors.append("Rico BTR declared baseline reference or training configuration changed")
        original_bytes = archive.read("inputs/canonical-original.json")
        original = json.loads(original_bytes)
        if original["max_steps"] != 18000 or hashlib.sha256(original_bytes).hexdigest() != protocol["canonical_level_sha256"]:
            errors.append("Rico RL archived input or control limit changed")
        errors.extend(level_errors(root, original_bytes))
        equivalence = json.loads(archive.read("results/input-equivalence.json"))
        if (equivalence["maximum_absolute_difference"] != 0 or equivalence["observation_vectors_compared"] != 2064
                or equivalence["training_data"] is not False):
            errors.append("Rico RL observation-equivalence probe changed")
        for train, run in runs.items():
            frozen_run = next(r for r in grid["runs"] if r["training_seed"] == train)
            if any(run[k] != frozen_run[k] for k in frozen_run):
                errors.append("Rico RL checkpoint or initial-weight identities changed")
            prefix = "runs/" + run["name"] + "/"
            manifest = json.loads(archive.read(prefix + "manifest.json"))
            training = json.loads(archive.read(prefix + "training_summary.json"))
            frozen = json.loads(archive.read(prefix + "level.json"))
            physical = copy.deepcopy(frozen)
            selected = next(v for v in physical["variants"] if v["id"] == "main")
            selected.pop("reward")
            if physical != original or original.get("waypoints") or original.get("checkpoints"):
                errors.append("Rico RL changed physics/spawn/goal or introduced navigation data")
            if manifest != run["manifest"] or training != run["training_summary"]:
                errors.append("Rico RL archived training metadata changed")
            if (manifest["seed"] != train or manifest["pure_reinforcement_learning"] is not True
                    or manifest["algorithm_label"] != ("ppo_control_vector" if algorithm == "ppo" else "btr_style_vector")
                    or manifest["demonstrations"] is not False or manifest["requested_transitions"] != 524288
                    or manifest["native_library_sha256"] != protocol["native_sha256"]
                    or training["transitions"] != 524288 or training["stop_reason"] != "transition_budget"
                    or training["archive_episodes"] != 0 or training["archive_successes"] != 0
                    or training["archive_cells"] != 0 or manifest["task_signature"]["task"]["start_fraction"] != 1.0):
                errors.append("Rico RL training budget or full-spawn contract changed")
            if algorithm == "btr" and (
                    manifest["replay_samples_per_transition"] != 4 or manifest["n_step"] != 3
                    or manifest["learning_starts"] != 2048 or manifest["epsilon_decay_transitions"] != 300000
                    or manifest["learner"]["quantiles"] != 8):
                errors.append("Rico BTR archived learner configuration differs from the declared control")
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
                errors.append("Rico RL raw full-start episode contract changed")
    return errors


def noisy_evaluation_errors(root, report):
    """Keep seeded network noise separate from training and uniform exploration."""
    root = Path(root)
    protocol = report["protocol"]
    errors = []
    if (not report["complete"] or protocol["policy"] != "noisy_net"
            or protocol["uniform_exploration_epsilon"] != 0 or protocol["training_updates"] is not False
            or protocol["training_seeds"] != [0, 1, 2] or protocol["evaluation_seeds"] != [100, 1000, 10000]
            or protocol["action_noise"] != [0, .1] or protocol["external_control_cap"] != 1800
            or protocol["checkpoint_selection"] != "all_three_final_models_and_matching_untrained_baselines"
            or report["long_course_solution"] is not False or report["original_game_equivalence"] is not False):
        return ["Rico NoisyNet frozen-policy protocol or bounded scope changed"]
    rows = report["results"]
    keys = [(r["training_seed"], r["weights"], r["seed"], r["action_noise"]) for r in rows]
    expected = set(itertools.product((0, 1, 2), ("trained_final", "untrained_initial"), (100, 1000, 10000), (0, .1)))
    if len(keys) != 36 or set(keys) != expected or report["cells"] != 36 or report["episodes"] != 576:
        return ["Rico NoisyNet final models, baselines or evaluation cells were filtered"]
    if report["summary"] != summarize(rows):
        errors.append("Rico NoisyNet summary differs from its raw rows")
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Rico NoisyNet source archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("Rico NoisyNet archive inventory changed")
        for name, value in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != value:
                errors.append("Rico NoisyNet archived input changed")
        frozen = json.loads(archive.read("results/evaluation.json"))
        if frozen["results"] != rows or frozen["models"] != report["models"] or frozen["protocol"] != protocol:
            errors.append("Rico NoisyNet complete outcomes differ from the frozen evaluator")
        if hashlib.sha256(archive.read("helpers/evaluate_sunshine_rico_btr_noisy_20261125.py")).hexdigest() != protocol["evaluator_sha256"]:
            errors.append("Rico NoisyNet declared evaluator source changed")
        parent_bytes = archive.read("inputs/prior-btr-report.json")
        parent = json.loads(parent_bytes)
        if (hashlib.sha256(parent_bytes).hexdigest() != protocol["prior_report_sha256"]
                or parent != json.loads((root / "benchmarks/sunshine_rico_btr_pure_rl_20261125.json").read_text(encoding="utf-8"))):
            errors.append("Rico NoisyNet reference to the earlier greedy evaluation changed")
        parents = {r["training_seed"]: r for r in parent["runs"]}
        if (protocol["native_sha256"] != parent["protocol"]["native_sha256"]
                or protocol["canonical_level_sha256"] != parent["protocol"]["canonical_level_sha256"]):
            errors.append("Rico NoisyNet changed the evaluated native build or original input")
        models = report["models"]
        if (len(models) != 6 or {(m["training_seed"], m["weights"]) for m in models} != set(itertools.product((0, 1, 2), ("trained_final", "untrained_initial")))
                or any(m["parameters_sha256_before"] != m["parameters_sha256_after"] or m["checkpoint_sha256"] != m["checkpoint_sha256_after"] for m in models)):
            errors.append("Rico NoisyNet learned parameters or frozen checkpoint files changed")
        for row in rows:
            run = parents[row["training_seed"]]
            expected_checkpoint = run["checkpoint_sha256"] if row["weights"] == "trained_final" else run["baseline_checkpoint_sha256"]
            states = row["results"]
            if (row["policy"] != "noisy_net" or row["network_noise"] is not True
                    or row["uniform_exploration_epsilon"] != 0 or row["archive_used"] is not False
                    or row["start"] != "full_spawn" or row["cap"] != 1800 or row["episodes"] != 16 or len(states) != 16
                    or row["checkpoint_sha256"] != expected_checkpoint or row["target"] != "canonical_original"
                    or row["level_sha256"] != protocol["canonical_level_sha256"] or row["native_sha256"] != protocol["native_sha256"]
                    or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
                    or row["successes"] != sum(s["success"] for s in states)
                    or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
                    or row["externally_capped"] != sum(s["externally_capped"] for s in states)
                    or row["action_noise"] == 0 and row["random_action_draws"] != 0
                    or any(not 0 < s["steps"] <= 1800 or s["success"] and (
                        "shine_6603" not in s["collected"] or not s["terminated"] or s["externally_capped"]
                        or s["stars"] < 1 or s["health"] <= 0) for s in states)):
                errors.append("Rico NoisyNet raw full-spawn episode contract changed")
    return errors
