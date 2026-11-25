"""Integrity/scope checks for separately searched DS Thwomp-seed traversals."""
import hashlib
import json
from pathlib import Path
import zipfile


def semantic(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    path = root / report["source_archive"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS star-4 source archive changed")
    rows = report["results"]
    clock = report.get("clock", "fast")
    if (not report["complete"] or not report["full_start"] or report["required_seeds"] != list(range(8))
            or report["canonical_max_steps"] != 7200 or report["single_robust_policy"] is not False
            or report["original_game_equivalence"] is not False or report["training_data"] is not False
            or clock not in ("slow", "fast")
            or report["scope"] != f"fixed_{clock}_clock_with_seeded_reference_enemy_rng"
            or len(rows) != 8 or [r["results"][0]["seed"] for r in rows] != list(range(8))):
        return [*errors, "DS star-4 seed coverage or bounded reachability scope changed"]
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("DS star-4 archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS star-4 archived input changed")
        if json.loads(archive.read("results/accepted-replays.json"))["results"] != rows:
            errors.append("DS star-4 raw acceptance differs from the frozen result")
        canonical = json.loads(archive.read("inputs/canonical-level.json"))
        if canonical != json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8")):
            errors.append("DS star-4 current input differs from its accepted level")
        if canonical["max_steps"] != 7200:
            errors.append("DS star-4 canonical budget changed")
        if clock == "fast":
            extended = json.loads(archive.read("inputs/extended-search-level.json"))
            if extended["max_steps"] != 12000:
                errors.append("DS star-4 canonical/search budget distinction changed")
            extended["max_steps"] = canonical["max_steps"]
            if canonical != extended:
                errors.append("DS star-4 prototype changed geometry/physics/goals")
        terminals = json.loads(archive.read("results/accepted-terminal-states.json"))
        probe = json.loads(archive.read("search/short-v2-eight-seeds.json" if clock == "fast" else "search/single-input-eight-seeds.json"))
        if (report["single_input_probe"] != {"episodes": 8, "successes": probe["successes"], "controls": probe["controls"]}
                or probe["successes"] != 1 or len(probe["results"]) != 8
                or sum(s["success"] for s in probe["results"]) != 1):
            errors.append("DS star-4 single-input failure evidence changed")
        if clock == "fast":
            cuts = json.loads(archive.read("search/idle-cut-grid.json"))
            if (report["idle_cut_probe"] != {"cases": 8, "episodes": 64, "successes": 0}
                    or len(cuts["results"]) != 8 or any(r["successes"] != 0 or len(r["results"]) != 8 for r in cuts["results"])):
                errors.append("DS star-4 failed input-cut grid was filtered")
        else:
            grid = json.loads(archive.read("search/upper-phase-wait-grid.json"))
            attempts = grid["attempts"]
            if (not grid["accepted"] or report["phase_wait_probe"] != {
                    "wait_controls": list(range(0, 421, 30)), "first_accepted_wait_controls": 420}
                    or [a["wait_controls"] for a in attempts] != list(range(0, 421, 30))
                    or any(a["result"] is not None and a["result"]["distance"] < .8 for a in attempts[:-1])
                    or attempts[-1]["result"] is None or attempts[-1]["result"]["distance"] >= .8
                    or not attempts[-1]["result"]["grounded_endpoint"]):
                errors.append("DS star-4 slow-clock phase failures or accepted landing changed")
        for seed, row in enumerate(rows):
            record = json.loads(archive.read(row["sequence"]))
            current = json.loads((root / row["sequence"]).read_text(encoding="utf-8"))
            terminal = terminals[seed]
            state = terminal["state"]
            if (semantic(record) != row["sequence_semantic_sha256"] or semantic(current) != row["sequence_semantic_sha256"]
                    or record["simulation_seed"] != seed or record["seed_specific"] is not True
                    or record["variant"] != f"star_4_{clock}" or record["character"] != "luigi"
                    or record["required_collected"] != ["ds_ttc_star_4_a0_t1_002"]
                    or not 0 < record["steps"] <= 7200 or len(record["controls"]) != record["steps"]
                    or row["episodes"] != 1 or row["successes"] != 1 or not row["expected_steps_match"]
                    or row["native_sha256"] != report["native_sha256"]
                    or row["results"][0]["steps"] != record["steps"] or row["results"][0]["stars"] != 1
                    or terminal["seed"] != seed or not state["success"] or state["steps"] != record["steps"]
                    or state["health"] != 8 or state["deaths"] != 0 or state["stars"] != 1
                    or "ds_ttc_star_4_a0_t1_002" not in state["collected"]):
                errors.append("DS star-4 separate full-spawn replay contract mismatch")
    return errors
