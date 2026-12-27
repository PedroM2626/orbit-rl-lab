"""Verify that a Rico Ex0 revision reproduces the archived canonical evaluations."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from evidence_archive import full_archive


REPORT = "benchmarks/rico_ex0_rotation_candidate_20261128.json"
LEVEL = "levels/sms_rico_ex0_original.json"
ACTOR = "rollblocky_4138_collision"
STUDIES = {
    "ppo": (72, ("sunshine_rico_pure_rl_20261125.json",)),
    "btr": (54, ("sunshine_rico_btr_pure_rl_20261125.json", "sunshine_rico_btr_noisy_eval_20261125.json")),
    "history": (144, ("rico_action_history_20261125.json",)),
}


def digest(data):
    return sha256(data).hexdigest()


def semantic_hash(document):
    return digest(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())


def evaluation_key(seed, row):
    return seed, row.get("action_history"), row["policy"], row["seed"], row["action_noise"]


def verify_paired_evaluations(root, report, bundle):
    for study, (cells, filenames) in STUDIES.items():
        archived = [
            row for filename in filenames
            for row in json.loads((root / "benchmarks" / filename).read_bytes())["results"]
            if row["target"] == "canonical_original"
        ]
        for weights in ("trained_final", "untrained_initial"):
            expected = {
                evaluation_key(row["training_seed"], row): row
                for row in archived if row["weights"] == weights
            }
            cohort = report["frozen_policy_evaluations"][weights][study]
            data = json.loads(bundle.read(cohort["member"]))
            rows = data["rows"]
            if (len(rows) != cells or len(expected) != cells or cohort["cells"] != cells
                    or cohort["equal_cells"] != cells or cohort["episodes_per_level"] != cells * 16
                    or cohort["distinct_checkpoints"] != len({row["checkpoint_sha256"] for row in rows})):
                raise ValueError(f"Incomplete Rico revision comparison for {study}/{weights}")
            if (data["old_level_sha256"] != report["archived_level_sha256"]
                    or data["candidate_level_sha256"] != report["candidate_level_sha256"]
                    or data["native_sha256"] != cohort["native_sha256"]
                    or data.get("weights", "trained_final") != weights):
                raise ValueError(f"Different inputs in Rico revision comparison for {study}/{weights}")
            for pair in rows:
                replay = pair["current"]
                reference = expected.pop(evaluation_key(pair["training_seed"], replay))
                if (replay != pair["candidate"] or pair["checkpoint_sha256"] != reference["checkpoint_sha256"]
                        or replay["episodes"] != 16
                        or any(replay[key] != reference[key] for key in (
                            "initial_observation_sha256", "action_sha256", "results",
                        ))):
                    raise ValueError(f"Rico revision changed an archived evaluation for {study}/{weights}")


def level_errors(root, archived_bytes):
    """Check the original input hash and require measured evidence for any live revision."""
    root = Path(root)
    try:
        archived = json.loads(archived_bytes)
        active_bytes = (root / LEVEL).read_bytes()
        active = json.loads(active_bytes)
        report_path = root / REPORT
        if active == archived and not report_path.is_file():
            return []
        report = json.loads(report_path.read_bytes())
        if (report["active_level"] != LEVEL or report["actor"] != ACTOR
                or report["applied_to_active_level"] is not True
                or digest(archived_bytes) != report["archived_level_sha256"]
                or semantic_hash(active) != report["candidate_level_semantic_sha256"]):
            raise ValueError("Rico Ex0 input does not match the measured revision")
        original = deepcopy(archived)
        mesh = next(mesh for mesh in original["meshes"] if mesh["id"] == ACTOR)
        changes = report["changed_actor_fields"]
        if (set(changes) != {"motion", "rotation"}
                or changes["motion"]["candidate"] != {
                    **mesh["motion"], "axis": changes["motion"]["candidate"]["axis"],
                }):
            raise ValueError("Rico Ex0 revision may change only the documented actor orientation")
        for field, change in changes.items():
            if mesh[field] != change["current"]:
                raise ValueError("Rico Ex0 revision starts from a different actor")
            mesh[field] = change["candidate"]
        if original != active:
            raise ValueError("Rico Ex0 revision changed geometry outside the documented actor")
        if digest(active_bytes) != report["candidate_level_sha256"]:
            raise ValueError("Rico Ex0 active input fingerprint differs from the evaluated file")
        bundle_path = full_archive(root, report["source_archive"])
        if digest(bundle_path.read_bytes()) != report["source_archive_sha256"]:
            raise ValueError("Rico Ex0 revision archive changed")
        with ZipFile(bundle_path) as bundle:
            inventory = report["archive_sha256"]
            if (len(bundle.namelist()) != len(inventory) or set(bundle.namelist()) != set(inventory)
                    or any(digest(bundle.read(name)) != checksum for name, checksum in inventory.items())):
                raise ValueError("Rico Ex0 revision evidence does not match its archive inventory")
            verify_paired_evaluations(root, report, bundle)
    except (BadZipFile, OSError, KeyError, StopIteration, TypeError, ValueError) as error:
        return [f"Rico Ex0 archived input comparison failed: {error}"]
    return []
