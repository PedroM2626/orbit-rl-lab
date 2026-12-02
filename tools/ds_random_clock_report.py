"""Archive the DS level before and after the random clock and write the evidence report.

The level before is the committed one: `git show <parent commit>:levels/ttc_ds_original.json` saved at BEFORE."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "tests")]
import ds_clock_oracle as oracle
import test_ds_clock as fixture_module
from ds_random_clock_evidence import REPORT, evidence_errors
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from sm64ds_clock_source import NOTICE, SOURCE

BEFORE = ROOT / "runs/ds_random_clock/out/ttc_ds_original.before.json"
ARCHIVE = "benchmarks/sources/ds_random_clock_20261202.zip"
FRAMES = 2400


def digest(data):
    return hashlib.sha256(data).hexdigest()


def native_check(library):
    level, order = fixture_module.fixture()
    comparisons = 0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "level.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        seeds = [0, 1, 5]
        with BatchEnv(path, num_envs=len(seeds), seed=0, library=library) as env:
            machines = [[fixture_module.make(a, c, p) for _, a, c, p in order] for _ in seeds]
            rngs = [[seed] for seed in range(len(seeds))]
            actions = np.zeros((len(seeds), 5), np.float32)
            for frame in range(FRAMES):
                env.step(actions)
                for i in range(len(seeds)):
                    for machine in machines[i]:
                        machine.step(rngs[i])
                    state = env.state(i)
                    if state["ds_rng_state"] != rngs[i][0]:
                        raise SystemExit(f"RNG differs at {frame}")
                    for (name, *_), machine in zip(order, machines[i]):
                        if state["ds_clocks"][name] != machine.state():
                            raise SystemExit(f"{name} differs at {frame}")
                        comparisons += 1
    return {"controls": FRAMES, "seeds": seeds, "mechanisms_per_run": len(order),
            "state_comparisons": comparisons, "mismatches": 0}


def behaviour():
    """What each random mechanism does over 3,600 controls (two minutes) in 200 episodes."""
    out = {}
    parameters = fixture_module.PARAMETERS
    index = fixture_module.CLOCKS.index("random")
    for actor, rows in parameters.items():
        moving, draws, extremes = [], [], []
        for seed in range(200):
            rng = [seed]
            machine = fixture_module.make(actor, "random", rows[index])
            active, count, low, high = 0, 0, 0, 0
            for _ in range(3600):
                before = rng[0]
                machine.step(rng)
                count += rng[0] != before
                state = machine.state()
                active += state["rate"] != 0
                low, high = min(low, state["offset_fixed"]), max(high, state["offset_fixed"])
            moving.append(active / 3600)
            draws.append(count)
            extremes.append((low, high))
        out[actor] = {"fraction_of_controls_moving": {"mean": round(float(np.mean(moving)), 3),
                                                       "min": round(min(moving), 3), "max": round(max(moving), 3)},
                      "rng_draws_per_3600_controls": {"mean": round(float(np.mean(draws)), 1),
                                                       "min": min(draws), "max": max(draws)},
                      "offset_range_fixed": [min(e[0] for e in extremes), max(e[1] for e in extremes)]}
    return out


def main():
    library = _find_library(None)
    before = json.loads(BEFORE.read_text(encoding="utf-8-sig"))
    level_path = ROOT / "levels/ttc_ds_original.json"
    after = json.loads(level_path.read_text(encoding="utf-8-sig"))
    members = {"inputs/level-before.json": json.dumps(before, separators=(",", ":"), sort_keys=True).encode(),
               "inputs/level-after.json": json.dumps(after, separators=(",", ":"), sort_keys=True).encode()}
    archive = ROOT / ARCHIVE
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, (2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zipped.writestr(info, data)
    added = [v["id"] for v in after["variants"] if v["id"].endswith("_random")]
    families = {}
    for mesh in after["meshes"]:
        if mesh["id"].endswith("_random"):
            name = mesh["source"]["internal_name"]
            families[name] = families.get(name, 0) + 1
    report = {
        "kind": "ds_random_clock_added_to_the_level",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": ("levels/ttc_ds_original.json gains the random clock setting: the variants star_N_random and "
                  "hundred_coins_star_N_random and one mechanism mesh per source actor for them, each driven by "
                  "its source state machine (ds_clock). The slow, fast and stopped variants are unchanged."),
        "original_game_equivalence": False,
        "training_data": False,
        "source": SOURCE,
        "notice": NOTICE,
        "oracle": "tools/ds_clock_oracle.py, an independent integer port; tests/test_ds_clock.py compares it with the native state",
        "native_sha256": digest(Path(library).read_bytes()),
        "oracle_check": native_check(library),
        "random_clock_behaviour": behaviour(),
        "added": {"variants": len(added), "mechanism_meshes": sum(families.values()), "mechanism_meshes_by_actor": families},
        "source_archive": ARCHIVE,
        "source_archive_sha256": digest(archive.read_bytes()),
        "archive_sha256": {name: digest(data) for name, data in members.items()},
    }
    (ROOT / REPORT).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    errors = evidence_errors(ROOT, report)
    print("errors:", errors)
    print(json.dumps(report["oracle_check"]), json.dumps(report["added"]))


if __name__ == "__main__":
    main()
