"""Integrity/scope checks for separately searched DS Thwomp-seed traversals."""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive


DS_THWOMP_REPORTS = (
    "benchmarks/ttc_ds_thwomp_seed_plans_20261125.json",
    "benchmarks/ttc_ds_thwomp_slow_seed_plans_20261125.json",
    "benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json",
)
# The recordings in `examples/` today: the slow and fast ones were searched again when those clocks' mechanisms
# began to follow the source (2 December), so the earlier reports above stand for their archived routes.
DS_STAR4_CURRENT_REPORTS = (
    "benchmarks/ttc_ds_star4_fast_seed_plans_20261202.json",
    "benchmarks/ttc_ds_star4_slow_seed_plans_20261202.json",
    "benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json",
)
# Plans that walked through a brick and were recorded again on 26 December, when the bricks had become solid.
# On 30 December some again, when a hit from below began to break the coin blocks.
# The last report replays every recording on the level of that day.
DS_REROUTED_REPORTS = (
    "benchmarks/ttc_ds_star4_rerouted_plans_20261226.json",
    "benchmarks/ttc_ds_star4_star5_rerouted_plans_20261226.json",
    "benchmarks/ttc_ds_red_coins_star7_rerouted_plans_20261226.json",
    "benchmarks/ttc_ds_hundred_coins_rerouted_plans_20261226.json",
    "benchmarks/ttc_ds_coin_blocks_rerouted_plans_20261230.json",
    "benchmarks/ttc_ds_all_recordings_raw_20261230.json",
)


def current_rows(root, rows):
    """The rows of a report, with the plans that were recorded again in the place of their older ones."""
    newer = {}
    for path in (Path(root) / name for name in DS_REROUTED_REPORTS):
        if path.is_file():
            newer.update({row["sequence"]: row for row in json.loads(path.read_text(encoding="utf-8"))["results"]})
    return [newer.get(row["sequence"], row) for row in rows]


def semantic(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        errors.append("DS star-4 source archive changed")
    rows = report["results"]
    clock = report.get("clock", "fast")
    if (not report["complete"] or not report["full_start"] or report["required_seeds"] != list(range(8))
            or report["canonical_max_steps"] != 7200 or report["single_robust_policy"] is not False
            or report["original_game_equivalence"] is not False or report["training_data"] is not False
            or clock not in ("slow", "fast", "stopped")
            or report["scope"] != f"fixed_{clock}_clock_with_seeded_reference_enemy_rng"
            or len(rows) != 8 or [r["results"][0]["seed"] for r in rows] != list(range(8))):
        return [*errors, "DS star-4 seed coverage or bounded reachability scope changed"]
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            errors.append("DS star-4 archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                errors.append("DS star-4 archived input changed")
        from ds_responses_evidence import rows_match
        if not rows_match(root, json.loads(archive.read("results/accepted-replays.json"))["results"], rows):
            errors.append("DS star-4 raw acceptance differs from the frozen result")
        from ds_responses_evidence import level_before_responses
        # The level these proofs saw, before it gained the measured responses.
        canonical = level_before_responses(root, json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8")))
        if clock == "stopped":
            level_matches = report["level_semantic_sha256"] == semantic(canonical)
        else:
            level_matches = json.loads(archive.read("inputs/canonical-level.json")) == canonical
        if not level_matches:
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
        probe_name = {
            "fast": "short-v2-eight-seeds.json",
            "slow": "single-input-eight-seeds.json",
            "stopped": "stopped-single-input-eight-seeds.json",
        }[clock]
        probe = json.loads(archive.read(f"search/{probe_name}"))
        expected_probe_successes = 3 if clock == "stopped" else 1
        if (report["single_input_probe"] != {"episodes": 8, "successes": probe["successes"], "controls": probe["controls"]}
                or probe["successes"] != expected_probe_successes or len(probe["results"]) != 8
                or sum(s["success"] for s in probe["results"]) != expected_probe_successes):
            errors.append("DS star-4 single-input failure evidence changed")
        if clock == "fast":
            cuts = json.loads(archive.read("search/idle-cut-grid.json"))
            if (report["idle_cut_probe"] != {"cases": 8, "episodes": 64, "successes": 0}
                    or len(cuts["results"]) != 8 or any(r["successes"] != 0 or len(r["results"]) != 8 for r in cuts["results"])):
                errors.append("DS star-4 failed input-cut grid was filtered")
        elif clock == "slow":
            grid = json.loads(archive.read("search/upper-phase-wait-grid.json"))
            attempts = grid["attempts"]
            if (not grid["accepted"] or report["phase_wait_probe"] != {
                    "wait_controls": list(range(0, 421, 30)), "first_accepted_wait_controls": 420}
                    or [a["wait_controls"] for a in attempts] != list(range(0, 421, 30))
                    or any(a["result"] is not None and a["result"]["distance"] < .8 for a in attempts[:-1])
                    or attempts[-1]["result"] is None or attempts[-1]["result"]["distance"] >= .8
                    or not attempts[-1]["result"]["grounded_endpoint"]):
                errors.append("DS star-4 slow-clock phase failures or accepted landing changed")
        else:
            search = json.loads(archive.read("search/stopped-seed-search.json"))
            attempts = search["results"]
            if ([a["seed"] for a in attempts] != list(range(8))
                    or not all(a["accepted"] for a in attempts)
                    or report["phase_alignment"] != {
                        "shared_prefix_controls": search["shared_prefix_controls"],
                        "wait_controls_by_seed": [a["attempts"][-1]["wait"] for a in attempts],
                    }
                    or [a["terminal_control"] for a in attempts] != [r["results"][0]["steps"] for r in rows]):
                errors.append("DS star-4 stopped-clock phase alignment differs from the frozen search")
            cohorts = report["runtime_verification"]
            if [(c["runtime"], c["mode"]) for c in cohorts] != [
                ("windows-gnu", "raw"), ("windows-msvc", "raw"), ("linux-gnu", "raw")
            ]:
                errors.append("DS star-4 stopped-clock runtime coverage changed")
            for cohort in cohorts:
                replay = json.loads(archive.read(f"replays/{cohort['source']}"))
                seeds = [r["seed"] for r in replay["results"]]
                if (not replay["full_start"] or replay["snapshot_restores"] != 0
                        or replay["native_sha256"] != cohort["native_sha256"]
                        or replay["runtime"] != cohort["runtime"] or replay["mode"] != cohort["mode"]
                        or seeds != report["required_seeds"] or cohort["seeds"] != seeds
                        or cohort["accepted"] != len(seeds)
                        or cohort["adjustments_by_seed"] != [0] * len(seeds)
                        or any(not r["accepted"] or r["minimum_health"] != 8 or r["adjustments"] != 0
                               for r in replay["results"])):
                    errors.append("DS star-4 stopped-clock runtime replay contract mismatch")
        for seed, row in enumerate(rows):
            record = json.loads(archive.read(row["sequence"]))
            current = json.loads((root / row["sequence"]).read_text(encoding="utf-8"))
            terminal = terminals[seed]
            state = terminal["state"]
            from ds_fixed_clock_evidence import replaced_route
            if (semantic(record) != row["sequence_semantic_sha256"]
                    or (semantic(current) != row["sequence_semantic_sha256"] and not replaced_route(root, clock, record, current))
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
