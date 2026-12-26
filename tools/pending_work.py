"""Inventory objective coverage without turning missing evidence into impossibility.

The current work scope follows LEVEL_COMPLETION_PROGRESS.md. Other imported
levels and raw importer diagnostics are inventoried separately. They are not
automatically added to the agreed course-completion scope.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from audit_docs import DS_RANDOM_REPORTS, N64_RANDOM_REPORTS, replay_errors, semantic_hash
from ds_star4_evidence import DS_STAR4_CURRENT_REPORTS, current_rows
from verify_collections import evidence_errors as collection_errors
from verify_inspections import evidence_errors as inspection_errors

START = "<!-- pending-objectives:start -->"
END = "<!-- pending-objectives:end -->"
CORE = {
    "twisty_trials_original.json",
    "tick_tock_clock_original.json",
    "ttc_ds_original.json",
    "center_of_the_universe_original.json",
}


def level_scope(filename, variant):
    requested = filename in CORE or (
        filename.startswith("sms_") and filename.endswith("_original.json")
    )
    if not requested:
        return "additional_import_or_authored_level"
    if (
        filename == "center_of_the_universe_original.json"
        and variant["id"] != "course_before_bowser"
    ):
        return "original_bowser_fight_outside_scope"
    if filename == "tick_tock_clock_original.json" and variant["id"].startswith(
        "static_"
    ):
        return "inspection_without_terminal_goal"
    if filename.startswith("sms_") and variant["id"] == "collect":
        return "collection_without_terminal_goal"
    return "requested_terminal_objective"


def evidence_index(root, reports):
    index, errors, inputs = {}, [], {}
    for filename, kind in reports:
        document = json.loads((root / filename).read_text(encoding="utf-8-sig"))
        inputs[filename] = semantic_hash(document)
        if document.get("full_start") is not True:
            errors.append(f"Report does not attest full-start replay: {filename}")
            continue
        if kind == "separate_seed_plan" and "required_seeds" in document:
            required = document["required_seeds"]
            if (not isinstance(required, list) or not required
                    or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in required)
                    or len(set(required)) != len(required)):
                errors.append(f"Invalid required seed cohort: {filename}")
                continue
            groups = {}
            for row in document["results"]:
                key = (row["level"], row["variant"])
                groups.setdefault(key, []).extend(r["seed"] for r in row["results"])
            if not groups or any(len(seeds) != len(required) or set(seeds) != set(required) for seeds in groups.values()):
                errors.append(f"Incomplete required seed coverage: {filename}")
                continue
        for row in current_rows(root, document["results"]):
            failures = replay_errors(root, [row])
            if kind == "fixed_recording" and row["episodes"] < 8:
                failures.append(
                    f"Fewer than eight accepted full-start replays: {row['sequence']}"
                )
            errors.extend(failures)
            if failures:
                continue
            key = (row["level"].replace("\\", "/"), row["variant"])
            index.setdefault(key, []).append(
                {
                    "kind": kind,
                    "sequence": row["sequence"],
                    "episodes": row["episodes"],
                    "seeds": [r["seed"] for r in row["results"]],
                    "character": row.get("character"),
                    "native_sha256": row["native_sha256"],
                }
            )
    return index, errors, inputs


def diagnostics(document):
    report = document.get("import_report") or document.get("metadata", {}).get(
        "import_report", {}
    )
    result = {
        key: report[key]
        for key in (
            "unmapped_actor_counts",
            "movement_not_ported",
            "stage_signal_consumers_not_ported",
            "skipped_collision_types",
            "warnings",
        )
        if report.get(key)
    }
    counts = Counter()
    for record in report.get("unsupported_records", []):
        if isinstance(record, dict):
            label = (
                record.get("internal_name")
                or record.get("behavior")
                or record.get("macro")
                or record.get("category")
                or record.get("reason", "unspecified")
            )
            reason = record.get("reason", "unspecified")
            counts[(str(label), str(reason))] += 1
    if counts:
        result["raw_unsupported_record_groups"] = [
            {"label": label, "reason": reason, "count": count}
            for (label, reason), count in sorted(counts.items())
        ]
    return result


def inventory(root):
    root = Path(root).resolve()
    evidence, errors, inputs = evidence_index(
        root,
        (
            ("benchmarks/course_sequences.json", "fixed_recording"),
            *((path, "separate_seed_plan") for path in N64_RANDOM_REPORTS),
            *((path, "separate_seed_plan") for path in DS_STAR4_CURRENT_REPORTS),
            *((path, "separate_seed_plan") for path in DS_RANDOM_REPORTS),
        ),
    )
    levels, objectives, nonterminal = [], [], []
    collection_path = root / "benchmarks/nonterminal_collections.json"
    if collection_path.is_file():
        collection_report = json.loads(collection_path.read_text(encoding="utf8"))
        inputs["benchmarks/nonterminal_collections.json"] = semantic_hash(collection_report)
        if collection_report.get("full_start") is not True:
            errors.append("Collection report does not attest full-start replay")
        else:
            for row in collection_report["results"]:
                failures = collection_errors(root, row)
                errors.extend(failures)
                if not failures:
                    key = (row["level"].replace("\\", "/"), row["variant"])
                    evidence.setdefault(key, []).append({
                        "kind": "nonterminal_coin_collection",
                        "sequence": row["sequence"], "episodes": row["episodes"],
                        "seeds": [r["seed"] for r in row["results"]],
                        "character": row.get("character"), "native_sha256": row["native_sha256"],
                    })
    inspection_relative = "benchmarks/nonterminal_inspections.json"
    inspection_path = root / inspection_relative
    if inspection_path.is_file():
        report = json.loads(inspection_path.read_bytes())
        inputs[inspection_relative] = semantic_hash(report)
        failures = inspection_errors(root, report)
        errors.extend(failures)
        if not failures:
            for row in report["results"]:
                key = (report["level"], row["variant"])
                evidence.setdefault(key, []).append({
                    "kind": "nonterminal_collision_inspection", "report": inspection_relative,
                    "native_sha256": report["native_sha256"], "seeds": [r["seed"] for r in row["seeds"]],
                })
    evidence_states = {
        "fixed_recording": "fixed_recording_verified",
        "nonterminal_coin_collection": "nonterminal_collection_verified",
        "nonterminal_collision_inspection": "nonterminal_inspection_verified",
    }
    seen = set()
    for path in sorted((root / "levels").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        relative = path.relative_to(root).as_posix()
        items = {c["id"] for c in document.get("collectibles", [])}
        variants = []
        for variant in document.get("variants", []):
            key = (relative, variant["id"])
            seen.add(key)
            scope = level_scope(path.name, variant)
            found = evidence.get(key, [])
            kinds = {entry["kind"] for entry in found}
            state = next(
                (status for kind, status in evidence_states.items() if kind in kinds),
                "separate_seed_plans_only" if found else "no_current_canonical_replay",
            )
            row = {
                "level": relative,
                "variant": variant["id"],
                "name": variant.get("name", variant["id"]),
                "scope": scope,
                "goal": variant.get("goal_star"),
                "evidence_status": state,
                "evidence": found,
            }
            if scope == "requested_terminal_objective" and not row["goal"]:
                errors.append(
                    f"Terminal objective has no goal: {relative}:{variant['id']}"
                )
            if row["goal"] and row["goal"] not in items:
                errors.append(f"Missing goal item: {relative}:{variant['id']}")
            if scope == "requested_terminal_objective":
                objectives.append(row)
            elif scope in (
                "collection_without_terminal_goal",
                "inspection_without_terminal_goal",
            ):
                nonterminal.append(row)
            variants.append(row)
        levels.append(
            {
                "level": relative,
                "level_semantic_sha256": semantic_hash(document),
                "variants": variants,
                "importer_diagnostics": diagnostics(document),
            }
        )
    for key in sorted(set(evidence) - seen):
        errors.append(f"Replay refers to an absent variant: {key}")
    counts = Counter(r["evidence_status"] for r in objectives)
    return {
        "schema_version": 1,
        "scope": "Current course ledger: Twisty, TTC N64/DS, Center before Bowser, Sunshine secrets",
        "limits": "Coverage means existence of replay evidence for the recorded character/build, not every character, a learned policy, original-game equivalence or impossibility of missing routes. Raw importer diagnostics can overlap later adapters and include visuals/metadata; they are not automatically unimplemented gameplay requirements.",
        "report_semantic_sha256": inputs,
        "summary": {
            "level_files_inventoried": len(levels),
            "requested_terminal_objectives": len(objectives),
            "fixed_recording_verified_objectives": counts["fixed_recording_verified"],
            "objectives_with_separate_seed_plans_only": counts[
                "separate_seed_plans_only"
            ],
            "unverified_terminal_objectives": counts["no_current_canonical_replay"],
            "nonterminal_requested_variants": len(nonterminal),
            "nonterminal_collections_verified": sum(r["evidence_status"] == "nonterminal_collection_verified" for r in nonterminal),
            "nonterminal_inspections_verified": sum(r["evidence_status"] == "nonterminal_inspection_verified" for r in nonterminal),
        },
        "requested_objectives": objectives,
        "nonterminal_requested_variants": nonterminal,
        "levels": levels,
        "errors": errors,
    }


def markdown(report):
    s = report["summary"]
    lines = [
        START,
        f"There are **{s['requested_terminal_objectives']} terminal objectives** in the core scope: "
        f"**{s['fixed_recording_verified_objectives']}** with a verified fixed recording, "
        f"**{s['objectives_with_separate_seed_plans_only']}** with separate per-seed plans, and "
        f"**{s['unverified_terminal_objectives']} still without a verified canonical replay**.",
        "",
        "### Objectives still without replay evidence",
        "",
        "| File | Variant | Mission |",
        "| --- | --- | --- |",
    ]
    for row in report["requested_objectives"]:
        if row["evidence_status"] == "no_current_canonical_replay":
            name = row["name"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{Path(row['level']).name}` | `{row['variant']}` | {name} |"
            )
    if not s["unverified_terminal_objectives"]:
        # An empty table reads like missing data.
        lines[-2:] = ["None: every objective has either a verified fixed recording or per-seed plans."]
    lines += [
        "",
        "### Variants without a terminal goal",
        "",
        "These variants are excluded from the star-mission count. Collection requires gathering every active coin from spawn without dying, respawning, or triggering a terminal success. Optional items are excluded from this criterion.",
        "",
        "| File | Variant | Type | Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for row in report["nonterminal_requested_variants"]:
        label = (
            "Collection without Shine"
            if row["scope"] == "collection_without_terminal_goal"
            else "Collision inspection"
        )
        proof = {
            "nonterminal_collection_verified": "Collection verified across 8 seeds",
            "nonterminal_inspection_verified": "Native inspection verified across 8 seeds",
        }.get(row["evidence_status"], "Pending")
        lines.append(f"| `{Path(row['level']).name}` | `{row['variant']}` | {label} | {proof} |")
    return "\n".join(lines + [END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Explicitly refresh generated inventory and Markdown",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / "benchmarks/pending_work.json"
    doc = root / "docs/PENDING_WORK.md"
    text = doc.read_text(encoding="utf8")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    retail_present = all((root / "levels" / name).is_file() for name in CORE)
    if not retail_present:
        if args.write:
            raise SystemExit(
                "Local retail imports (levels/*_original.json) are required for --write"
            )
        old = json.loads(target.read_text(encoding="utf8")) if target.exists() else None
        if old is None:
            raise SystemExit("benchmarks/pending_work.json is missing")
        expected = markdown(old)
        mismatch = not pattern.search(text) or pattern.search(text)[0] != expected
        print(
            json.dumps(
                {
                    **old["summary"],
                    "retail_imports_present": False,
                    "errors": [],
                    "out_of_date": mismatch,
                },
                indent=2,
            )
        )
        return int(bool(mismatch)) if args.check else 0
    report = inventory(root)
    expected = markdown(report)
    if args.write:
        if not pattern.search(text):
            raise ValueError("PENDING_WORK.md needs inventory markers")
        doc.write_text(pattern.sub(lambda _: expected, text), encoding="utf8")
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        text = doc.read_text(encoding="utf8")
    old = json.loads(target.read_text(encoding="utf8")) if target.exists() else None
    mismatch = (
        old != report or not pattern.search(text) or pattern.search(text)[0] != expected
    )
    print(
        json.dumps(
            {**report["summary"], "errors": report["errors"], "out_of_date": mismatch},
            indent=2,
        )
    )
    return int(bool(report["errors"] or mismatch)) if args.check else 0


if __name__ == "__main__":
    raise SystemExit(main())
