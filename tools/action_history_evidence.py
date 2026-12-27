"""Audit the finite paired own-command-history study without running private weights."""
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from rico_rotation_evidence import level_errors
from sunshine_rico_evidence import summarize as summarize_cells


def summarize(rows):
    return [{"action_history": mode, **row}
            for mode in ("zero", "requested")
            for row in summarize_cells([r for r in rows if r["action_history"] == mode])]


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    protocol = report["protocol"]
    if (not report["complete"] or report["original_game_equivalence"] is not False
            or report["long_course_solution"] is not False or protocol["history_modes"] != ["zero", "requested"]
            or protocol["training_seeds"] != [0, 1, 2] or protocol["algorithm"] != "ppo"
            or protocol["variant"] != "main" or protocol["canonical_level"] != "levels/sms_rico_ex0_original.json"
            or protocol["observation"] != "vector" or protocol["observation_values"] != 69
            or protocol["actions"] != "compact21" or protocol["control_values"] != 5
            or protocol["transitions_per_run"] != 1048576 or protocol["start_fraction"] != 1.0
            or protocol["training_action_noise"] != 0 or protocol["demonstrations"] is not False
            or protocol["archive_starts"] is not False
            or protocol["checkpoint_selection"] != "all_six_final_checkpoints_no_best_seed_selection"
            or protocol["history_semantics"] != "Previous requested policy controls before optional action replacement, zero at full episode resets. No executed-action corruption feedback or external recordings."
            or protocol["evaluation"] != {
                "targets": ["frozen_task", "canonical_original"], "policy_modes": ["greedy", "sampled"],
                "seeds": [100, 1000, 10000], "action_noise": [0, .01, .05, .1], "episodes_per_cell": 16,
                "external_control_cap": 1800, "baseline": "matching_untrained_initial_weights_on_original"}):
        return ["Action-history study protocol, input information or bounded scope changed"]
    runs = {(r["action_history"], r["training_seed"]): r for r in report["runs"]}
    if len(report["runs"]) != 6 or set(runs) != set(itertools.product(("zero", "requested"), (0, 1, 2))):
        return ["Action-history final training runs were filtered"]
    for seed in range(3):
        pair = [runs[(mode, seed)] for mode in ("zero", "requested")]
        if (pair[0]["manifest"]["parameters"] != pair[1]["manifest"]["parameters"]
                or pair[0]["initial_parameters_sha256"] != pair[1]["initial_parameters_sha256"]):
            errors.append("Action-history pair has unequal parameter count or initialization")
    rows = report["results"]
    keys = [tuple(r[k] for k in ("action_history", "training_seed", "weights", "target", "policy", "seed", "action_noise")) for r in rows]
    expected = {(mode, train, weights, target, policy, seed, noise)
                for mode, train, policy, seed, noise in itertools.product(("zero", "requested"), (0, 1, 2), ("greedy", "sampled"), (100, 1000, 10000), (0, .01, .05, .1))
                for weights, targets in (("trained_final", ("frozen_task", "canonical_original")), ("untrained_initial", ("canonical_original",)))
                for target in targets}
    if len(keys) != 432 or set(keys) != expected or report["cells"] != 432 or report["episodes"] != 6912:
        return [*errors, "Action-history complete policy/baseline evaluation grid changed"]
    if report["summary"] != summarize(rows):
        errors.append("Action-history summary differs from raw outcomes")
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("Action-history source archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("Action-history source inventory changed")
        for name, value in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != value:
                errors.append("Action-history archived input changed")
        if json.loads(archive.read("protocol.json")) != protocol:
            errors.append("Action-history frozen declaration changed")
        for name, value in protocol["source_sha256"].items():
            if hashlib.sha256(archive.read("source/" + name)).hexdigest() != value:
                errors.append("Action-history frozen learner source changed")
        for name, value in protocol["scripts_sha256"].items():
            if hashlib.sha256(archive.read("helpers/" + name)).hexdigest() != value:
                errors.append("Action-history declared training/evaluation script changed")
        grid = json.loads(archive.read("results/evaluation.json"))
        if not grid["complete"] or grid["results"] != rows:
            errors.append("Action-history final outcomes or failures were filtered")
        original_bytes = archive.read("inputs/canonical-original.json")
        original = json.loads(original_bytes)
        if (hashlib.sha256(original_bytes).hexdigest() != protocol["canonical_level_sha256"]
                or original["max_steps"] != 18000):
            errors.append("Action-history original input or native cap changed")
        errors.extend(level_errors(root, original_bytes))
        for key, run in runs.items():
            mode, train = key
            frozen_run = next(r for r in grid["runs"] if (r["action_history"], r["training_seed"]) == key)
            if any(run[k] != frozen_run[k] for k in frozen_run):
                errors.append("Action-history model identities differ from the frozen evaluator")
            prefix = "runs/" + run["name"] + "/"
            manifest = json.loads(archive.read(prefix + "manifest.json"))
            training = json.loads(archive.read(prefix + "training_summary.json"))
            frozen = json.loads(archive.read(prefix + "level.json"))
            physical = copy.deepcopy(frozen)
            next(v for v in physical["variants"] if v["id"] == "main").pop("reward")
            task = manifest["task_signature"]["task"]
            if physical != original or original.get("waypoints") or original.get("checkpoints"):
                errors.append("Action-history study changed physical inputs or supplied navigation")
            if (manifest != run["manifest"] or training != run["training_summary"]
                    or manifest["seed"] != train or manifest["pure_reinforcement_learning"] is not True
                    or manifest["demonstrations"] is not False or manifest["requested_transitions"] != 1048576
                    or manifest["native_library_sha256"] != protocol["native_sha256"]
                    or manifest["initial_parameters_sha256"] != run["initial_parameters_sha256"]
                    or task["action_history"] != mode or task["start_fraction"] != 1.0
                    or manifest["task_signature"]["observation_shape"] != [69]
                    or training["transitions"] != 1048576 or training["stop_reason"] != "transition_budget"
                    or training["archive_cells"] != 0 or training["archive_episodes"] != 0 or training["archive_successes"] != 0):
                errors.append("Action-history learner metadata, input size or full-start budget changed")
        for row in rows:
            run = runs[(row["action_history"], row["training_seed"])]
            states = row["results"]
            expected_checkpoint = run["checkpoint_sha256"] if row["weights"] == "trained_final" else run["baseline_checkpoint_sha256"]
            level_hash = protocol["canonical_level_sha256"] if row["target"] == "canonical_original" else run["manifest"]["task_signature"]["level_sha256"]
            if (row["episodes"] != 16 or len(states) != 16 or row["cap"] != 1800 or row["observation_values"] != 69
                    or row["initial_history_nonzero_values"] != 0 or row["start"] != "full_spawn" or row["archive_used"] is not False
                    or row["checkpoint_sha256"] != expected_checkpoint or row["level_sha256"] != level_hash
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
                errors.append("Action-history raw full-start episode contract changed")
    return errors
