"""Check repository documentation links and derive its current evidence summary.

This does not prove every prose assertion or validate external websites. Historical
experiment reports remain historical; imported assets and replays are not policies.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from verify_collections import evidence_errors as collection_errors
from tutorial_evidence import tutorial_errors, goal_contract_errors, seed_extension_errors
import sms_timing
from electric_rail_evidence import evidence_errors as electric_rail_errors
from collapse_evidence import evidence_errors as collapse_errors
from lava_prominence_evidence import evidence_errors as lava_errors
from cuda_batch_evidence import evidence_errors as cuda_batch_errors
from ttc_cage_evidence import evidence_errors as cage_errors, star5_errors, star2_errors
from action_noise_evidence import evidence_errors as action_noise_errors
from ds_star_switch_evidence import evidence_errors as ds_switch_deadline_errors
from ds_thwomp_evidence import evidence_errors as ds_thwomp_errors
from native_ds_evidence import evidence_errors as native_ds_errors
from ds_star4_evidence import DS_STAR4_CURRENT_REPORTS, DS_THWOMP_REPORTS, current_rows, evidence_errors as ds_star4_errors
from sunshine_rico_evidence import evidence_errors as rico_policy_errors, noisy_evaluation_errors as rico_noisy_errors
from action_history_evidence import evidence_errors as action_history_errors
from ds_redcoin_evidence import evidence_errors as ds_redcoin_errors, fast_evidence_errors as ds_redcoin_fast_errors
from ds_silver_star_evidence import evidence_errors as ds_silver_star_errors
from evidence_archive import WithheldEvidence, manifest_errors

START = "<!-- verified-summary:start -->"
END = "<!-- verified-summary:end -->"
N64_RANDOM_REPORTS = (
    "benchmarks/ttc_n64_random_cage_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_hand_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_red_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_pit_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_bars_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_thwomp_seed_plans_20261201.json",
    "benchmarks/ttc_n64_random_hundred_seed_plans_20261201.json",
)


# Seed-specific routes on the DS random clock (December 2, 2026), one report per mission.
DS_RANDOM_REPORTS = (
    "benchmarks/ttc_ds_random_hand_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_red_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred1_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred6_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred2_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred3_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred4_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred5_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_hundred7_seed_plans_20261202.json",
    "benchmarks/ttc_ds_random_cage_seed_plans_20261205.json",
    "benchmarks/ttc_ds_random_star2_seed_plans_20261205.json",
    "benchmarks/ttc_ds_random_thwomp_seed_plans_20261205.json",
    "benchmarks/ttc_ds_random_bars_seed_plans_20261205.json",
    "benchmarks/ttc_ds_random_silver_seed_plans_20261205.json",
)


def semantic_hash(document):
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def without_fences(text):
    result, fence = [], None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif marker[1][0] == fence:
                fence = None
            continue
        if fence is None:
            result.append(line)
    return "\n".join(result)


def anchors(text):
    counts, result = Counter(), set()
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", without_fences(text), re.M):
        heading = re.sub(r"<[^>]+>", "", heading)
        slug = re.sub(r"[^\w\s-]", "", heading.lower()).replace(" ", "-")
        suffix = f"-{counts[slug]}" if counts[slug] else ""
        counts[slug] += 1
        result.add(slug + suffix)
    result.update(re.findall(r'<a\s+(?:id|name)=["\']([^"\']+)', text))
    return result


def check_links(root, paths):
    root = Path(root).resolve()
    problems, optional, external = [], [], 0
    for path in paths:
        # Canonicalize both sides: Windows TEMP can use RUNNER~1 while resolve()
        # expands the root to runneradmin; aliases must not break relative_to().
        path = Path(path).resolve()
        text = without_fences(path.read_text(encoding="utf-8-sig"))
        for raw in re.findall(r"!?\[[^\]]*\]\(([^\n)]+)\)", text):
            target = raw.strip().split(' "', 1)[0].strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or target.startswith("//"):
                external += 1
                continue
            destination = (
                (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            )
            label = {"document": path.relative_to(root).as_posix(), "target": target}
            if not destination.exists():
                if set(destination.parts) & {
                    "runs",
                    "local_assets",
                    "roms",
                    "target",
                    ".venv",
                }:
                    optional.append(label)
                else:
                    problems.append({**label, "reason": "missing repository target"})
            elif parsed.fragment and destination.suffix.lower() == ".md":
                if unquote(parsed.fragment) not in anchors(
                    destination.read_text(encoding="utf-8-sig")
                ):
                    problems.append({**label, "reason": "missing Markdown anchor"})
    return problems, optional, external


def replay_errors(root, rows):
    root = Path(root).resolve()
    errors = []
    for row in rows:
        if not (
            row["episodes"] > 0
            and row["episodes"] == row["successes"] == len(row["results"])
            and row["expected_steps_match"]
            and all(r["success"] for r in row["results"])
        ):
            errors.append(f"Incomplete replay evidence: {row['sequence']}")
        documents = {}
        for key in ("sequence", "level"):
            document = json.loads((root / row[key]).read_text(encoding="utf-8-sig"))
            documents[key] = document
            if semantic_hash(document) != row.get(key + "_semantic_sha256"):
                errors.append(f"Stale {key} fingerprint: {row['sequence']}")
        sequence = documents["sequence"]
        if (
            row.get("variant") != sequence.get("variant")
            or (root / sequence.get("level", "")).resolve()
            != (root / row["level"]).resolve()
            or any(
                row.get(key) != sequence.get(key)
                for key in ("character", "secondary_nozzle")
            )
            or type(sequence.get("steps")) is not int
            or sequence.get("steps", 0) < 1
            or any(r.get("steps") != sequence.get("steps") for r in row["results"])
        ):
            errors.append(
                f"Replay metadata does not match saved controls: {row['sequence']}"
            )
    return errors


def has_local_retail_imports(root):
    root = Path(root)
    return (
        (root / "levels/ttc_ds_original.json").is_file()
        and (root / "levels/twisty_trials_original.json").is_file()
    )


def evidence_facts(root):
    root = Path(root)
    retail_present = has_local_retail_imports(root)
    report = json.loads(
        (root / "benchmarks/course_sequences.json").read_text(encoding="utf8")
    )
    errors = manifest_errors(root)
    not_published = set()

    def check(verify, *arguments):
        try:
            errors.extend(verify(*arguments))
        except WithheldEvidence as reason:
            not_published.add(str(reason))

    random_count = 0
    ds_seed_count = 0
    if retail_present:
        errors.extend(replay_errors(root, current_rows(root, report["results"])))
        for filename in N64_RANDOM_REPORTS + DS_RANDOM_REPORTS:
            random_report = json.loads((root / filename).read_text(encoding="utf8"))
            random_rows = random_report["results"]
            errors.extend(replay_errors(root, current_rows(root, random_rows)))
            if random_report.get("full_start") is not True:
                errors.append(
                    f"N64 random-clock report lacks full-start evidence: {filename}"
                )
            if "required_seeds" in random_report:
                seeds = [
                    result["seed"] for row in random_rows for result in row["results"]
                ]
                if seeds != random_report["required_seeds"] or seeds != list(range(8)):
                    errors.append(f"Incomplete N64 random-clock seed cohort: {filename}")
                archive = root / random_report["source_archive"]
                if (
                    not archive.is_file()
                    or hashlib.sha256(archive.read_bytes()).hexdigest()
                    != random_report["source_archive_sha256"]
                ):
                    errors.append(f"N64 random-clock source archive changed: {filename}")
            random_count += len(random_rows)
        ds_redcoin_report = json.loads(
            (root / "benchmarks/ds_redcoin_slow_completion_20261125.json").read_text(
                encoding="utf8"
            )
        )
        check(ds_redcoin_errors, root, ds_redcoin_report)
        ds_redcoin_fast_report = json.loads(
            (root / "benchmarks/ds_redcoin_fast_completion_20261125.json").read_text(
                encoding="utf8"
            )
        )
        check(ds_redcoin_fast_errors, root, ds_redcoin_fast_report)
        for filename in DS_THWOMP_REPORTS:
            ds_seed_report = json.loads((root / filename).read_text(encoding="utf8"))
            check(ds_star4_errors, root, ds_seed_report)
        for filename in DS_STAR4_CURRENT_REPORTS:
            ds_seed_report = json.loads((root / filename).read_text(encoding="utf8"))
            errors.extend(replay_errors(root, current_rows(root, ds_seed_report["results"])))
            if (
                ds_seed_report.get("full_start") is not True
                or ds_seed_report.get("required_seeds") != list(range(8))
                or [
                    r["seed"]
                    for row in ds_seed_report["results"]
                    for r in row["results"]
                ]
                != list(range(8))
            ):
                errors.append(f"Incomplete DS star-4 seed cohort: {filename}")
            ds_seed_count += len(ds_seed_report["results"])
    else:
        for filename in N64_RANDOM_REPORTS + DS_RANDOM_REPORTS:
            random_count += len(
                json.loads((root / filename).read_text(encoding="utf8"))["results"]
            )
        for filename in DS_STAR4_CURRENT_REPORTS:
            ds_seed_count += len(
                json.loads((root / filename).read_text(encoding="utf8"))["results"]
            )
    ds_silver_star_report = json.loads(
        (root / "benchmarks/ds_silver_star_20261125.json").read_text(encoding="utf8")
    )
    check(ds_silver_star_errors, root, ds_silver_star_report)
    collection_report = json.loads(
        (root / "benchmarks/nonterminal_collections.json").read_text(encoding="utf8")
    )
    if collection_report.get("full_start") is not True:
        errors.append("Collection report does not attest full-start replay")
    if retail_present:
        for row in collection_report["results"]:
            check(collection_errors, root, row)
    tutorial = json.loads(
        (root / "benchmarks/tutorial_pure_rl_20261123.json").read_text(encoding="utf8")
    )
    check(tutorial_errors, root, tutorial)
    goal_contract = json.loads(
        (root / "benchmarks/tutorial_goal_contract_20261123.json").read_text(
            encoding="utf8"
        )
    )
    check(goal_contract_errors, root, goal_contract)
    seed_extension = json.loads(
        (root / "benchmarks/tutorial_training_seeds_20261123.json").read_text(
            encoding="utf8"
        )
    )
    check(seed_extension_errors, root, seed_extension)
    cuda_batch = json.loads(
        (root / "benchmarks/tutorial_cuda_batch_20261124.json").read_text(
            encoding="utf8"
        )
    )
    check(cuda_batch_errors, root, cuda_batch)
    if retail_present:
        cage = json.loads(
            (root / "benchmarks/ttc_ds_cage_clocks_20261124.json").read_text(
                encoding="utf8"
            )
        )
        check(cage_errors, root, cage)
        star5 = json.loads(
            (root / "benchmarks/ttc_ds_star5_clocks_20261124.json").read_text(
                encoding="utf8"
            )
        )
        check(star5_errors, root, star5)
    star2 = json.loads(
        (root / "benchmarks/ttc_ds_star2_clocks_20261124.json").read_text(
            encoding="utf8"
        )
    )
    check(star2_errors, root, star2)
    if retail_present:
        ds_deadline = json.loads(
            (root / "benchmarks/ds_star_switch_deadline_20261124.json").read_text(
                encoding="utf8"
            )
        )
        check(ds_switch_deadline_errors, root, ds_deadline)
        ds_thwomp = json.loads(
            (root / "benchmarks/ds_thwomp_20261124.json").read_text(encoding="utf8")
        )
        check(ds_thwomp_errors, root, ds_thwomp)
    ds_native = json.loads(
        (root / "benchmarks/native_ds_build_20261124.json").read_text(encoding="utf8")
    )
    check(native_ds_errors, root, ds_native)
    action_noise = json.loads(
        (root / "benchmarks/tutorial_action_noise_20261124.json").read_text(
            encoding="utf8"
        )
    )
    check(action_noise_errors, root, action_noise)
    rico_policy = json.loads(
        (root / "benchmarks/sunshine_rico_pure_rl_20261125.json").read_text(
            encoding="utf8"
        )
    )
    rico_btr = json.loads(
        (root / "benchmarks/sunshine_rico_btr_pure_rl_20261125.json").read_text(
            encoding="utf8"
        )
    )
    rico_noisy = json.loads(
        (root / "benchmarks/sunshine_rico_btr_noisy_eval_20261125.json").read_text(
            encoding="utf8"
        )
    )
    check(rico_noisy_errors, root, rico_noisy)
    history_study = json.loads(
        (root / "benchmarks/rico_action_history_20261125.json").read_text(
            encoding="utf8"
        )
    )
    electric_rail = json.loads(
        (root / "benchmarks/electric_rail_gravity_20261123.json").read_text(
            encoding="utf8"
        )
    )
    check(electric_rail_errors, root, electric_rail)
    collapse = json.loads(
        (root / "benchmarks/collapse_shrink_20261124.json").read_text(encoding="utf8")
    )
    lava = json.loads(
        (root / "benchmarks/lava_prominence_20261124.json").read_text(encoding="utf8")
    )
    if retail_present:
        check(rico_policy_errors, root, rico_policy)
        check(rico_policy_errors, root, rico_btr)
        check(action_history_errors, root, history_study)
        check(collapse_errors, root, collapse)
        check(lava_errors, root, lava)
    scenes = [
        json.loads(p.read_text(encoding="utf8"))
        for p in sorted((root / "levels").glob("sms_*_original.json"))
    ]
    motion = Counter()
    enabled = variants = timer_count = 0
    for scene in scenes:
        for switch in scene.get("switches", []):
            source = switch.get("source", {})
            if source.get("class") != "RedCoinSwitch":
                continue
            timer_count += 1
            timing = sms_timing.red_coin_timing(source["timer_raw"])
            if (
                source.get("timer_seconds") != timing["seconds"]
                or source.get("timer_internal_units") != timing["internal_units"]
                or source.get("timer_defaulted") != timing["defaulted"]
                or source.get("timer_rules") != sms_timing.RED_COIN_SOURCES
            ):
                errors.append(
                    f"Stale source-backed red-coin timer: {scene['id']}:{switch['id']}"
                )
            for item in scene.get("collectibles", []):
                spawn = item.get("spawn") or {}
                if (
                    item["kind"] == "red_coin"
                    and spawn.get("source") == switch["id"]
                    and spawn.get("lifetime_steps") != timing["lifetime_steps"]
                ):
                    errors.append(
                        f"Red-coin lifetime does not match source timer: {scene['id']}:{item['id']}"
                    )
        for mesh in scene["meshes"]:
            value = mesh.get("motion") or {}
            for family in ("normal_lift", "rail_block"):
                if family in value:
                    motion[family] += 1
        fludd = scene.get("fludd")
        for variant in scene["variants"]:
            variants += 1
            enabled += bool(
                fludd
                and (not fludd.get("variants") or variant["id"] in fludd["variants"])
            )
    ds_path = root / "levels/ttc_ds_original.json"
    ds = json.loads(ds_path.read_text(encoding="utf8")) if ds_path.is_file() else None
    return {
        "retail_imports_present": retail_present,
        "fixed_recordings": len(report["results"]),
        "episodes_per_fixed_recording": sorted(
            {r["episodes"] for r in report["results"]}
        ),
        "native_hashes_in_recorded_evidence": sorted(
            {r["native_sha256"] for r in report["results"]}
        ),
        "separately_planned_random_clock_seeds": random_count,
        "separately_planned_ds_thwomp_seeds": ds_seed_count,
        "nonterminal_collection_recordings": len(collection_report["results"]),
        "nonterminal_collection_episodes": sum(
            r["episodes"] for r in collection_report["results"]
        ),
        "tutorial_nominal_greedy": {
            r["variant"]: next(
                n for n in r["original_nominal"] if n["policy"] == "greedy"
            )
            for r in tutorial["results"]
        },
        "tutorial_goal_nominal_greedy": {
            r["variant"]: {
                key: r[key]
                for key in ("episodes", "successes", "clean_successes", "mean_steps")
            }
            for r in goal_contract["results"]
            if r["target_mode"] == "frozen_goal"
            and r["policy"] == "greedy"
            and r["seed"] == 0
            and r["action_noise"] == 0
        },
        "tutorial_training_seed_extension": {
            "training_seeds_per_task": [
                seed_extension["protocol"]["prior_training_seed"],
                *seed_extension["protocol"]["training_seeds"],
            ],
            "new_cells": seed_extension["cells"],
            "new_episodes": seed_extension["episodes"],
        },
        "tutorial_action_noise_evidence": {
            "runs": len(action_noise["runs"]),
            "cells": action_noise["cells"],
            "episodes": action_noise["episodes"],
        },
        "sunshine_rico_policy": {
            "training_seeds": len(rico_policy["runs"]),
            **{
                mode: next(
                    {
                        k: row[k]
                        for k in ("episodes", "successes", "clean_successes")
                    }
                    for row in rico_policy["summary"]
                    if row["weights"] == "trained_final"
                    and row["target"] == "canonical_original"
                    and row["policy"] == mode
                    and row["action_noise"] == 0
                )
                for mode in ("sampled", "greedy")
            },
        },
        "sunshine_rico_btr": {
            "greedy": next(
                {k: row[k] for k in ("episodes", "successes")}
                for row in rico_btr["summary"]
                if row["weights"] == "trained_final"
                and row["target"] == "canonical_original"
                and row["action_noise"] == 0
            ),
            "noisy_net": next(
                {k: row[k] for k in ("episodes", "successes")}
                for row in rico_noisy["summary"]
                if row["weights"] == "trained_final" and row["action_noise"] == 0
            ),
        },
        "rico_action_history": {
            mode: {
                policy: next(
                    {k: row[k] for k in ("episodes", "successes")}
                    for row in history_study["summary"]
                    if row["action_history"] == mode
                    and row["weights"] == "trained_final"
                    and row["target"] == "canonical_original"
                    and row["policy"] == policy
                    and row["action_noise"] == 0
                )
                for policy in ("greedy", "sampled")
            }
            for mode in ("zero", "requested")
        },
        "electric_rail_gravity_evidence": {
            "authored_cases": len(electric_rail["native_probe"]["results"]),
            "unchanged_owned_imports": len(electric_rail["owned_reimports"]["scenes"]),
        },
        "collapse_shrink_evidence": {
            "imported_tiles": sum(
                r["meshes_updated"] for r in collapse["level_updates"]
            ),
            "authored_cases": len(collapse["probe"]["results"]),
        },
        "lava_prominence_evidence": {
            "imported_actors": sum(
                r["new_actor_count"] for r in lava["level_updates"]
            ),
            "authored_cases": len(lava["probe"]["results"]),
        },
        "sunshine_scenes": len(scenes),
        "sunshine_variants": variants,
        "sunshine_fludd_enabled_variants": enabled,
        "sunshine_normal_lifts": motion["normal_lift"],
        "sunshine_rail_blocks": motion["rail_block"],
        "sunshine_source_backed_nominal_red_coin_timers": timer_count,
        "ds_variants": len(ds["variants"]) if ds else 0,
        "ds_collectibles": len(ds["collectibles"]) if ds else 0,
        "ds_import_counts": ds["metadata"]["import_report"]["counts"] if ds else {},
        "evidence_errors": errors,
        "evidence_not_published": sorted(not_published),
    }


def summary(facts):
    episodes = ", ".join(map(str, facts["episodes_per_fixed_recording"]))
    collection_count = facts["nonterminal_collection_recordings"]
    collection_label = "recording" if collection_count == 1 else "recordings"
    return (
        f"- **{facts['fixed_recordings']} fixed simulator recordings**, each with "
        f"{episodes} verified full-start replay episodes; "
        f"{facts['separately_planned_random_clock_seeds']} separate random-clock plans and "
        f"{facts['separately_planned_ds_thwomp_seeds']} separate DS Thwomp-seed plans. These are offline searches, not learned policies.\n"
        f"- **{collection_count} nonterminal collection {collection_label}**, with "
        f"{facts['nonterminal_collection_episodes']} accepted full-start episodes; no Shine or terminal success asserted.\n"
        f"- Sunshine: **{facts['sunshine_scenes']} scenes / {facts['sunshine_variants']} variants**, "
        f"FLUDD enabled in {facts['sunshine_fludd_enabled_variants']} variants, "
        f"{facts['sunshine_normal_lifts']} moving NormalLift and {facts['sunshine_rail_blocks']} RailBlock adapters; {facts['sunshine_source_backed_nominal_red_coin_timers']} source-backed nominal red-coin timers.\n"
        f"- TTC DS: **{facts['ds_variants']} objective/clock variants and {facts['ds_collectibles']} collectibles**.\n"
        f"- ElectricRail initial-gravity capture and fixed endpoint layers: {facts['electric_rail_gravity_evidence']['authored_cases']} authored before/after cases, {facts['electric_rail_gravity_evidence']['unchanged_owned_imports']} unchanged owned-disc imports; original-game equivalence remains unverified.\n"
        f"- CollapsePlane local-X/Z shrinking: {facts['collapse_shrink_evidence']['imported_tiles']} imported tiles and {facts['collapse_shrink_evidence']['authored_cases']} authored before/after cases; exact original trigger/frame timing and star-pointer interaction remain unverified.\n"
        f"- LavaProminence state sequence, rails and hidden body sensor: {facts['lava_prominence_evidence']['imported_actors']} imported actors and {facts['lava_prominence_evidence']['authored_cases']} authored before/after cases; clipping, original visuals/damage response and precise sensor/frame ordering remain unverified.\n"
        f"- Authored tutorial pure-RL pilot, default waypoint targets: `main` {facts['tutorial_nominal_greedy']['main']['successes']}/16 nominal greedy completions ({facts['tutorial_nominal_greedy']['main']['clean_successes']} without deaths); `coin_route` {facts['tutorial_nominal_greedy']['coin_route']['successes']}/16 ({facts['tutorial_nominal_greedy']['coin_route']['clean_successes']} without deaths). One training seed per task.\n"
        f"- Explicit final-goal target adapter, same frozen tutorial policies: `main` {facts['tutorial_goal_nominal_greedy']['main']['successes']}/16 nominal greedy completions ({facts['tutorial_goal_nominal_greedy']['main']['clean_successes']} without deaths); `coin_route` {facts['tutorial_goal_nominal_greedy']['coin_route']['successes']}/16 ({facts['tutorial_goal_nominal_greedy']['coin_route']['clean_successes']} without deaths). Perturbation failures remain.\n"
        f"- Tutorial training-seed follow-up: {len(facts['tutorial_training_seed_extension']['training_seeds_per_task'])} seeds per task, with {facts['tutorial_training_seed_extension']['new_cells']} new evaluation cells / {facts['tutorial_training_seed_extension']['new_episodes']} episodes; all final checkpoints are included in the [separate report](../benchmarks/tutorial_training_seeds_20261123.json).\n"
        f"- Matched tutorial training action corruption: {facts['tutorial_action_noise_evidence']['runs']} new final models, {facts['tutorial_action_noise_evidence']['cells']} cells / {facts['tutorial_action_noise_evidence']['episodes']} episodes; no uniform robustness benefit in the [complete finite study](../benchmarks/tutorial_action_noise_20261124.json).\n"
        f"- Short imported Sunshine Rico Ex0 `main`, {facts['sunshine_rico_policy']['training_seeds']} PPO training seeds: nominal sampled {facts['sunshine_rico_policy']['sampled']['successes']}/{facts['sunshine_rico_policy']['sampled']['episodes']}, greedy {facts['sunshine_rico_policy']['greedy']['successes']}/{facts['sunshine_rico_policy']['greedy']['episodes']} on the unchanged original level; every successful episode is death-free. All final models and failures are retained in the [finite pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json).\n"
        f"- Matched Rico Ex0 BTR-style controls: nominal greedy {facts['sunshine_rico_btr']['greedy']['successes']}/{facts['sunshine_rico_btr']['greedy']['episodes']}; frozen seeded NoisyNet policy {facts['sunshine_rico_btr']['noisy_net']['successes']}/{facts['sunshine_rico_btr']['noisy_net']['episodes']}. All three training seeds and their failures remain in the [greedy report](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json) and [NoisyNet extension](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json).\n"
        f"- Parameter-matched Rico Ex0 own-command-history study: requested-history nominal sampled {facts['rico_action_history']['requested']['sampled']['successes']}/144 versus zero-input {facts['rico_action_history']['zero']['sampled']['successes']}/144; greedy {facts['rico_action_history']['requested']['greedy']['successes']}/144 versus {facts['rico_action_history']['zero']['greedy']['successes']}/144. The [six-model finite ablation](../benchmarks/rico_action_history_20261125.json) does not establish a uniform benefit; default inputs remain unchanged.\n"
        "- Full original-game equivalence, robust pure-RL policies for long imported courses and transfer to the games remain unverified.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--update-summary", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "README.md",
        root / "python/README.md",
        *sorted((root / "benchmarks").glob("*.md")),
        *sorted((root / "docs").glob("*.md")),
    ]
    facts = evidence_facts(root)
    status = root / "docs/STATUS.md"
    text = status.read_text(encoding="utf-8-sig")
    expected = START + "\n" + summary(facts) + END
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    retail_present = facts.get("retail_imports_present", True)
    if args.update_summary:
        if not retail_present:
            raise ValueError(
                "Local retail imports (levels/*_original.json) are required for --update-summary"
            )
        if not pattern.search(text):
            raise ValueError("STATUS.md needs the verified-summary markers")
        text = pattern.sub(lambda _: expected, text)
        status.write_text(text, encoding="utf8")
    problems, optional, external = check_links(root, paths)
    mismatch = (
        (not pattern.search(text) or pattern.search(text)[0] != expected)
        if retail_present
        else (not pattern.search(text))
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "facts": facts,
        "documents_checked": [p.relative_to(root).as_posix() for p in paths],
        "document_sha256": {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        "repository_link_errors": problems,
        "optional_local_targets_not_present": optional,
        "external_links_not_checked": external,
        "summary_out_of_date": mismatch,
        "limits": "Checks local links/anchors, selected corpus counts and replay evidence fingerprints. It does not prove every prose claim, original-game equivalence or external website correctness; historical training experiments were not rerun.",
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
    print(
        json.dumps(
            {
                "documents": len(paths),
                "link_errors": problems,
                "evidence_errors": facts["evidence_errors"],
                "summary_out_of_date": mismatch,
            },
            indent=2,
        )
    )
    return (
        int(bool(problems or facts["evidence_errors"] or mismatch)) if args.check else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
