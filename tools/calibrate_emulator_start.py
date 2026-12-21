"""Measure native reset alignment against a completed retail replay."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BODY_RADIUS = 0.45
COURSES = {
    "sweet-sweet": ("sweet_sweet_original", "scenario_1"),
    "twisty": ("twisty_trials_original", "spinning_spinning"),
    "center": ("center_of_the_universe_original", "scenario_1"),
    # The local DS8 entry has setting 1, checked by ds_live.Live on load.
    "ttc": ("ttc_ds_original", "star_4_fast"),
}


def align_start(env, feet, minimum_steps=0, tolerance=0.001):
    """Advance neutral controls to the first matching grounded start, preserving phase pre-roll."""
    target = np.asarray(feet, dtype=float) / 100 + [0, BODY_RADIUS, 0]
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Expected finite XYZ in game units")
    idle = np.zeros((1, 5), dtype=np.float32)
    initial_error = math.dist(env.state()["position"], target)
    for _ in range(minimum_steps):
        env.step(idle)
    for step in range(61):
        state = env.state()
        error = math.dist(state["position"], target)
        if state["grounded"] and error <= tolerance:
            return dict(initial_error_m=initial_error, aligned_error_m=error,
                        steps=minimum_steps + step, position_m=state["position"])
        if step < 60:
            env.step(idle)
    raise ValueError(f"No grounded start within {tolerance} m, last error {error} m")


def calibrate(course, start, end):
    from mario_rl import BatchEnv

    name, variant = COURSES[course]
    path = ROOT / "levels" / (name + ".json")
    level = json.loads(path.read_text(encoding="utf-8"))
    goal_id = next(v["goal_star"] for v in level["variants"] if v["id"] == variant)
    goal = next(c["position"] for c in level["collectibles"] if c["id"] == goal_id)
    with BatchEnv(path, variant=variant) as env:
        aligned = align_start(env, start)
    # Use raw actor origin here. A world Y offset is invalid on spherical gravity.
    return dict(level=path.name, variant=variant, start=aligned, goal_id=goal_id,
                goal_position_m=goal, terminal_origin_to_goal_m=math.dist(np.array(end)/100, goal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=COURSES)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with args.trace.open() as stream:
        rows = [json.loads(line) for line in stream]
    if not rows[-1]["complete"]:
        parser.error("Incomplete game trace")
    print(json.dumps(calibrate(args.course, rows[0]["position"], rows[-1]["position"]), indent=2))
