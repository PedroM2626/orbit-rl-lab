"""Validate the finite, matched tutorial training-corruption study offline.

Checks archived inputs, records and complete evaluation coverage. Does not rerun
training or attest policy weights unavailable in a checkout of the repository.
"""
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


def summarize(rows):
    result = []
    for noise, target, policy, evaluation_noise in itertools.product(
        (0.0, 0.1), ("frozen_level", "original_native", "original_goal"),
        ("greedy", "sampled"), (0.0, 0.1, 0.2),
    ):
        group = [r for r in rows if (r["training_action_noise"], r["target"], r["policy"], r["action_noise"]) == (noise, target, policy, evaluation_noise)]
        episodes = sum(r["episodes"] for r in group)
        result.append({
            "training_action_noise": noise, "target": target, "policy": policy,
            "action_noise": evaluation_noise, "cells": len(group), "episodes": episodes,
            "successes": sum(r["successes"] for r in group),
            "clean_successes": sum(r["clean_successes"] for r in group),
            "externally_capped": sum(r["externally_capped"] for r in group),
            "mean_steps": sum(s["steps"] for r in group for s in r["results"]) / episodes if episodes else None,
        })
    return result


def evidence_errors(root, report):
    errors = []
    protocol = report["protocol"]
    archive_path = full_archive(root, report["source_archive"])
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Action-noise source archive changed")
    if (protocol["training_seeds"] != [0, 1, 2]
        or protocol["training_action_noise"] != [0.0, 0.1]
        or protocol["transitions_per_run"] != 1048576
        or protocol["variant"] != "main" or protocol["algorithm"] != "ppo"
        or protocol["start_fraction"] != 1 or protocol["archive_starts"]
        or protocol["demonstrations"]):
        errors.append("Action-noise fixed training protocol changed")
    runs = {(r["training_seed"], r["training_action_noise"]): r for r in report["runs"]}
    if len(report["runs"]) != 6 or set(runs) != set(itertools.product((0, 1, 2), (0.0, 0.1))):
        return [*errors, "Action-noise final checkpoints are incomplete"]
    expected_rows = []
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() or len(archive.namelist()) != len(set(archive.namelist())) or set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("Action-noise archive inventory mismatch")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Action-noise archived input changed: {name}")
        if json.loads(archive.read("protocol.json")) != protocol:
            errors.append("Action-noise protocol differs from its archive")
        execution = json.loads(archive.read("execution/evaluation-completion.json"))
        if execution != report["evaluation_execution"] or not execution["complete"] or len(execution["runs"]) != 6 or any(r["exit_code"] for r in execution["runs"]):
            errors.append("Action-noise evaluator execution records changed")
        for name, expected in protocol["source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append(f"Action-noise frozen source changed: {name}")
        for name, expected in protocol["scripts_sha256"].items():
            if hashlib.sha256(archive.read("evaluation/" + name)).hexdigest() != expected:
                errors.append("Action-noise frozen evaluation script changed")
        for name, field in (("tutorial-original.json", "original_level_sha256"), ("tutorial-without-waypoints.json", "derived_input_sha256")):
            if hashlib.sha256(archive.read("inputs/" + name)).hexdigest() != protocol[field]:
                errors.append("Action-noise source level changed")
        baseline = None
        for (seed, noise), run in sorted(runs.items()):
            prefix = f"runs/{run['name']}/"
            manifest, summary = run["manifest"], run["training_summary"]
            evaluation = json.loads(archive.read(prefix + "evaluation.json"))
            if (json.loads(archive.read(prefix + "manifest.json")) != manifest
                or json.loads(archive.read(prefix + "training_summary.json")) != summary):
                errors.append("Action-noise training records differ from archive")
            config = manifest["task_signature"]["task"]
            comparable = json.loads(json.dumps(manifest["task_signature"]))
            comparable["task"].pop("action_noise", None)
            comparable["task"]["seed"] = 0
            if baseline is None:
                baseline = (comparable, manifest["learner"])
            if (comparable, manifest["learner"]) != baseline:
                errors.append("Action-noise tasks differ beyond seed and corruption")
            frozen_bytes = archive.read(prefix + "level.json")
            level = json.loads(frozen_bytes)
            level_hash = hashlib.sha256(frozen_bytes).hexdigest()
            if (manifest["seed"] != seed or config["seed"] != seed
                or config.get("action_noise", 0) != noise
                or config["start_fraction"] != 1 or config["observation"] != "lidar"
                or config["num_envs"] != 16 or config["action_preset"] != "compact21"
                or not manifest["pure_reinforcement_learning"] or manifest["demonstrations"]
                or manifest["native_library_sha256"] != protocol["native_sha256"]
                or manifest["trainer_sha256"] != protocol["source_sha256"]["examples/train_learner_comparison.py"]
                or manifest["collector_sha256"] != protocol["source_sha256"]["python/mario_rl/rl_task.py"]
                or manifest["requested_transitions"] != protocol["transitions_per_run"]
                or manifest["device"] != "cpu" or manifest["torch_threads"] != 1
                or any(protocol["source_sha256"].get("python/mario_rl/" + name) != value for name, value in manifest["source_hashes"].items())
                or summary["transitions"] != protocol["transitions_per_run"]
                or summary["archive_episodes"] != 0 or summary["archive_cells"] != 0
                or summary["stop_reason"] != "transition_budget"
                or level_hash != manifest["task_signature"]["level_sha256"]
                or level.get("waypoints") or (level.get("reward") or {}).get("route")
                or any((v.get("reward") or {}).get("route") for v in level["variants"])):
                errors.append(f"Action-noise training contract mismatch: {run['name']}")
            if noise and not 0 < summary.get("changed_action_labels", 0) <= summary.get("random_action_draws", 0) <= summary["transitions"]:
                errors.append("Action-noise training replacement counts invalid")
            if (not evaluation["complete"] or evaluation["checkpoint_sha256"] != run["checkpoint_sha256"]
                or evaluation["native_sha256"] != protocol["native_sha256"]
                or evaluation["frozen_level_sha256"] != level_hash
                or evaluation["training_seed"] != seed or evaluation["training_action_noise"] != noise):
                errors.append("Action-noise frozen checkpoint identity mismatch")
            expected_rows.extend({**row, "training_seed": seed, "training_action_noise": noise, "checkpoint_sha256": run["checkpoint_sha256"]} for row in evaluation["results"])
    rows = report["results"]
    fields = ("training_seed", "training_action_noise", "target", "policy", "seed", "action_noise")
    key = lambda r: tuple(r[k] for k in fields)
    expected_grid = set(itertools.product((0, 1, 2), (0.0, 0.1), ("frozen_level", "original_native", "original_goal"), ("greedy", "sampled"), (0, 1, 2), (0.0, 0.1, 0.2)))
    if not report.get("complete") or len(rows) != 324 or {key(r) for r in rows} != expected_grid:
        return [*errors, "Action-noise evaluation grid is incomplete"]
    if sorted(rows, key=key) != sorted(expected_rows, key=key):
        errors.append("Action-noise outcomes differ from archived evaluations")
    for row in rows:
        states = row["results"]
        if (row["episodes"] != 16 or len(states) != 16
            or row["successes"] != sum(s["success"] for s in states)
            or row["clean_successes"] != sum(s["success"] and s["deaths"] == 0 for s in states)
            or row["mean_steps"] != sum(s["steps"] for s in states) / 16
            or row["externally_capped"] != sum(not (s["terminated"] or s["truncated"]) for s in states)
            or [s["seed"] for s in states] != list(range(row["seed"], row["seed"] + 16))
            or not 0 <= row["changed_action_labels"] <= row["random_action_draws"] <= 16 * 6000
            or (not row["action_noise"] and row["random_action_draws"] != 0)
            or any(s["success"] and (s["stars"] < 1 or not s["terminated"]) for s in states)):
            errors.append("Action-noise episode outcomes or counts invalid")
    if (report["cells"] != 324 or report["episodes"] != 5184
        or report["episodes"] != sum(r["episodes"] for r in rows)
        or report["summary"] != summarize(rows)):
        errors.append("Action-noise aggregate summary differs from outcomes")
    return errors
