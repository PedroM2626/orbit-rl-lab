"""The step that gave the DS Tick Tock Clock level its measured player responses.

Older DS evidence froze the level as it was when it was gathered. That level and the one
now in `levels/` differ in `player_physics` and nothing else; the archive of this step keeps
both, so that the older evidence can be checked against the level it was gathered on.
"""
import hashlib
import json
from pathlib import Path
import zipfile

from evidence_archive import full_archive
from ds_random_clock_evidence import level_before_random_clock

REPORT = "benchmarks/ds_measured_responses_20261201.json"
ADDED = ("ground_response", "discrete_gravity", "air_jump_response", "side_flip_response",
         "backflip_response", "long_jump_response")


def archived_levels(root, report=None):
    root = Path(root)
    if report is None:
        report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    path = full_archive(root, report["source_archive"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["source_archive_sha256"]:
        raise ValueError("DS measured-responses archive changed")
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist()) != set(report["archive_sha256"]):
            raise ValueError("DS measured-responses archive inventory changed")
        for name, expected in report["archive_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError("DS measured-responses archived input changed")
        return (json.loads(archive.read("inputs/level-before.json")),
                json.loads(archive.read("inputs/level-after.json")))


def level_before_responses(root, current):
    """The level an older piece of evidence saw, when `current` is the level with responses.

    A later step, the random clock, is undone first when `current` is the level that has it.
    """
    current = level_before_random_clock(root, current)
    path = Path(root) / REPORT
    if not path.is_file():
        return current
    before, after = archived_levels(root)
    return before if current == after else current


def evidence_errors(root, report):
    root = Path(root)
    errors = []
    if (report["kind"] != "ds_measured_player_responses_added_to_the_level"
            or report["original_game_equivalence"] is not False or report["training_data"] is not False):
        errors.append("DS measured-responses scope changed")
    before, after = archived_levels(root, report)
    current = json.loads((root / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if after != level_before_random_clock(root, current):
        errors.append("DS measured-responses current level differs from the archived one")
    plain = dict(after["player_physics"])
    for key in ADDED:
        plain.pop(key, None)
    if plain != before["player_physics"] or {**after, "player_physics": 0} != {**before, "player_physics": 0}:
        errors.append("DS measured-responses step changed more than the player responses")
    if set(after["player_physics"]) - set(before["player_physics"]) != set(ADDED):
        errors.append("DS measured-responses added the wrong responses")
    return errors


LEVEL_FIELDS = ("level_sha256", "level_semantic_sha256")


def rows_match(root, archived, current):
    """Archived replay rows, or the same rows now that the level has the measured responses.

    A replay of a route that the responses do not touch gives the same result on the new
    level; only the fingerprint of the level in its row differs.
    """
    if archived == current:
        return True
    level = json.loads((Path(root) / "levels/ttc_ds_original.json").read_text(encoding="utf-8"))
    if level_before_responses(root, level) == level:
        return False
    strip = lambda rows: [{k: v for k, v in row.items() if k not in LEVEL_FIELDS} for row in rows]
    return strip(archived) == strip(current)
