"""Window errors of the Galaxy courses with and without laws of the Petari decompilation.

For each course this takes the accepted calibration report of 21 December 2026
(benchmarks/physics_20261221/contacts/COURSE.json), applies its changes to the private
calibrated level, and measures the same held-out live traces as calibrated and with each
variant of --variants: petari_walk (ground_response.galaxy_walk with the constants of the
decompilation), petari_air (galaxy_air.frame_law, the air control of Mario::doAirWalk),
petari_air_fall and petari_all (with the fall cap, and with the walk too), shake,
petari_shake (galaxy_shake, the rule that turns the spin button into a spin, alone and with the
air control), petari_jump (petari_shake with galaxy_jump, the jump sequence and the press just
before landing), petari_full (all of these), petari_moves (petari_full with the walls, the
stance, the landing, the braking, the turn and the slide on steep floors of the game), petari_center
(petari_moves with the changing gravities, the hits and the fire of Galaxy 1), petari_luigi (petari_moves with
Luigi's constants, for recordings of him; calibrated_luigi is the calibrated level played by him
without them), petari_fall (terminal_speed at mMaxDropSpeed, 35 units per frame = 21 m/s)
and the long-jump launch of mJumpHeight[5] (15 units per frame) taken as 9.0 m/s
(long_launch_frame) or as 9.14 m/s, the launch of a continuous fall that matches the
game's per-frame heights under its 0.475 units per frame squared (long_launch_continuous).
The phases mix flights with landings, so `airborne` repeats the errors, split into level and
vertical metres, over the windows whose live frames all stay in the air.
Prints one JSON report. Traces are looked up under --traces (several roots allowed); --check
COURSE=TRACE measures other recordings than those of the report.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from fit_transfer_physics import evaluate, prepare, replace, run, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# MarioConst.cpp (mWalkSpeed 13 units per frame = 7.8 m/s, inertias, mSlowStartTime) and the
# speed tables of MarioWalk.cpp. The stick delay was measured on the frame traces.
PETARI_WALK = {
    "top": 7.8, "slow_start_frames": 10, "inertia_stop": .94, "inertia_max": .9,
    "inertia_start": .95, "inertia_release": .85, "inertia_after_jump": .8,
    "inertia_over_speed": .8, "after_jump_frames": 30, "targets": [0, .15, .25, .4, .5, .6, .8, 1.],
    "raise": [.15, .3, .45, .6, .7, .85, .99], "lower": [.02, .2, .4, .5, .65, .75, .98],
    "stick_delay_frames": 3}
LEVELS = {"twisty": "twisty_retail.json", "sweet-sweet": "sweet_sweet_retail.json",
          "center": "center_retail.json"}
VARIANTS = {"twisty": "spinning_spinning", "sweet-sweet": "scenario_1", "center": "course_before_bowser"}


def find(trace, roots):
    for root in roots:
        if (root / trace).exists():
            return root / trace
    raise FileNotFoundError(trace)


def with_walk(level):
    level["player_physics"]["ground_response"]["galaxy_walk"] = PETARI_WALK
    return level


def with_air(level):
    level["player_physics"]["galaxy_air"]["frame_law"] = {}  # the defaults are the game's constants
    return level


def with_physics(**values):
    def change(level):
        level["player_physics"].update(values)
        return level
    return change


def with_full(level):
    return with_physics(galaxy_shake=True, galaxy_jump={}, terminal_speed=21.0)(with_air(with_walk(level)))


def with_moves(level):
    """Every law; Galaxy 2 (Twisty Trials) stops harder than Galaxy 1."""
    second = level["id"].startswith("twisty")
    physics = with_full(level)["player_physics"]
    physics["ground_response"]["galaxy_walk"] = dict(
        PETARI_WALK, inertia_release=.5 if second else .85,
        brake=dict(run=.9, armed_frames=15, frames=33, inertia=.85),
        turn=dict(inertia_slip=.86) if second else {})
    physics.update(galaxy_wall={}, galaxy_jump=dict(landing_stick=.9))
    physics["galaxy_foot"] = dict(physics.get("galaxy_foot") or {}, stance={}, slope={}, wall_radius=.6)
    return level


def with_center(level):
    """Every law for a level of Galaxy 1 with several gravities, enemies, lava and fire."""
    physics = with_moves(level)["player_physics"]
    physics["galaxy_foot"]["stance"] = dict(ahead=True)
    physics.update(galaxy_gravity={}, galaxy_shock={}, galaxy_blow={})
    return level


def with_luigi(level):
    """Every law with Luigi's constants, for recordings of him."""
    level = with_moves(level)
    level["character"] = "luigi"
    second = level["id"].startswith("twisty")
    level["player_physics"]["galaxy_luigi"] = dict(inertia_brake=.98, inertia_slip=.95) if second else {}
    return level


def as_luigi(level):
    """The calibrated level played by Luigi without his constants: he only jumps higher."""
    level["character"] = "luigi"
    return level


VARIANTS = {
    "petari_luigi": with_luigi,
    "calibrated_luigi": as_luigi,
    "petari_air": with_air,
    "petari_air_fall": lambda level: with_physics(terminal_speed=21.0)(with_air(level)),
    "petari_all": lambda level: with_physics(terminal_speed=21.0)(with_air(with_walk(level))),
    "petari_shake": lambda level: with_physics(galaxy_shake=True)(with_air(level)),
    "petari_jump": lambda level: with_physics(galaxy_shake=True, galaxy_jump={})(with_air(level)),
    "petari_full": with_full,
    "petari_moves": with_moves,
    "petari_center": with_center,
    "shake": with_physics(galaxy_shake=True),
    "petari_walk": with_walk,
    "petari_fall": with_physics(terminal_speed=21.0),
    "long_launch_frame": with_physics(long_jump_speed=9.0),
    "long_launch_continuous": with_physics(long_jump_speed=(15 + 0.475 / 2) * 0.6),
}


def split(error, up):
    """Level and vertical length of a position error."""
    error, up = np.asarray(error, float), np.asarray(up, float)
    height = error @ up
    return float(np.linalg.norm(error - height * up)), float(abs(height))


def airborne(probe, level, variant, traces, offset, pool, horizons=(5, 10, 15)):
    """Errors after `horizons` controls of the windows that never touch a floor in the game."""
    def one(trace):
        data, _, phase = trace
        rows = []
        for item in run(probe, level, variant, data, phase + offset, 3, horizons):
            i = item["index"]
            for h, error in zip(horizons, item["errors"]):
                if not any(s["grounded"] for s in data[max(i - 1, 0):i + h + 1]):
                    rows.append((h, *split(error["position"], data[i]["up"])))
        return rows
    rows = [row for part in pool.map(one, traces) for row in part]
    table = {}
    for h in horizons:
        errors = np.array([row[1:] for row in rows if row[0] == h])
        if errors.size:
            table[h] = dict(n=len(errors), level_mean=float(errors[:, 0].mean()),
                            level_median=float(np.median(errors[:, 0])),
                            vertical_mean=float(errors[:, 1].mean()),
                            vertical_median=float(np.median(errors[:, 1])))
    return table


def compare(course, probe, roots, output, workers, variants=("petari_walk",), check=None):
    report = json.loads((ROOT / "benchmarks/physics_20261221/contacts" / f"{course}.json").read_text())
    level = ROOT / "local_assets/calibrated_levels" / LEVELS[course]
    if hashlib.sha256(level.read_bytes()).hexdigest() != report["level_sha256"]:
        raise ValueError(f"{level} is not the level of the {course} report")
    base = replace(json.loads(level.read_text()), report["changes"])
    traces = [prepare(find(t, roots), course)
              for t in check or [item["trace"] for item in report["check"]]]
    variant = VARIANTS[course]
    out = {}
    with ThreadPoolExecutor(workers) as pool:
        docs = [("calibrated", base)] + [(v, VARIANTS[v](json.loads(json.dumps(base)))) for v in variants]
        for name, doc in docs:
            path = output / f"{course}_{name}.json"
            path.write_text(json.dumps(doc))
            offset = report["changes"].get("phase", 0)
            table = evaluate(probe, path, variant, traces, offset, pool)
            out[name] = dict(score=score(table), all=table["all"],
                             airborne=airborne(probe, path, variant, traces, offset, pool),
                             phases={k: v for k, v in table.items() if k != "all"})
    return dict(course=course, traces=len(traces), **out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("output", type=Path, help="Folder for the private level copies")
    p.add_argument("--courses", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    p.add_argument("--traces", nargs="+", type=Path, default=[ROOT / "runs/retail"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--variants", nargs="+", default=["petari_walk"], choices=list(VARIANTS))
    p.add_argument("--check", nargs="+", default=[], metavar="COURSE=TRACE")
    args = p.parse_args()
    check = {}
    for item in args.check:
        course, trace = item.split("=", 1)
        check.setdefault(course, []).append(trace)
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps([compare(c, args.probe, args.traces, args.output, args.workers, args.variants, check.get(c))
                      for c in args.courses], indent=1))


if __name__ == "__main__":
    main()
