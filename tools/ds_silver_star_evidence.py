"""Validate the bounded Silver Star report against its frozen private inputs."""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from sm64ds_silver_star import SOURCE


def evidence_errors(root, report):
    errors = []
    if report.get("original_game_equivalence") is not False or report.get("full_start_goal_proof") is not False:
        errors.append("Silver Star nominal adapter is not original-game or full-course proof")
    if report.get("primary_source") != SOURCE:
        errors.append("Silver Star primary-source pin differs")
    oracle = report.get("source_method_oracle", {})
    if (oracle.get("frames"), oracle.get("native_environments"), oracle.get("field_comparisons"),
            oracle.get("mismatches")) != (150, 3, 1800, 0):
        errors.append("Silver Star source-method comparison cohort is incomplete")
    y, speed, expected = 0, 32 * 4096, []
    for frame in range(1, 151):
        speed = max(-32 * 4096, speed - 11 * 512)
        y += speed
        expected.append({"frame": frame, "source_y_fixed": y, "source_speed_y_fixed": speed,
                         "source_timer": max(0, 15 - frame), "source_pickup_eligible": frame >= 16})
    if oracle.get("rows") != expected:
        errors.append("Silver Star oracle lost source vertical/timer boundaries")
    try:
        archive = report["source_archive"]
        path = full_archive(root, archive["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != archive["sha256"]:
            errors.append("Silver Star frozen source archive hash differs")
            return errors
        with zipfile.ZipFile(path) as z:
            for name, expected_hash in report["archive_sha256"].items():
                if hashlib.sha256(z.read(name)).hexdigest() != expected_hash:
                    errors.append("Silver Star frozen payload differs: " + name)
            raw = json.loads(z.read("verification/native_verification.json"))
            if raw["source_method_oracle"] != oracle or raw["primary_source"] != SOURCE:
                errors.append("Silver Star report differs from frozen source-method measurements")
            if raw["native_sha256"] != report["native_sha256"]:
                errors.append("Silver Star native identity differs")
            cohorts = raw["imported_zero_input_samples"]
            summaries = []
            for cohort in cohorts:
                final = cohort["final_states"]
                if len(final) != 8 or len(cohort["initial_states"]) != 8 or cohort["seeds"] != list(range(8)):
                    errors.append("Silver Star imported zero-input seed cohort is incomplete")
                if any(len(state.get("ds_silver_stars", {})) != 5 for state in final + cohort["initial_states"]):
                    errors.append("Silver Star imported actor cohort differs")
                summaries.append({key: cohort[key] for key in ("clock", "seeds", "controls", "steps", "successes")})
            if summaries != report["imported_zero_input_samples"] or [c["clock"] for c in cohorts] != ["slow", "fast", "stopped"]:
                errors.append("Silver Star published samples omit or change a measured clock cohort")
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        errors.append("Silver Star frozen evidence is unavailable: " + str(exc))
    return errors
