"""Replay a recorded Dolphin scenario (dolphin_scenario.py) in the simulator and print both side by side.

  python tools/dolphin_scenario_compare.py CAPTURE.json [--library LIB] [--level LEVEL] [--variant V] [--from N --to M]
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from compare_dolphin import COURSES  # noqa: E402
from mario_rl import BatchEnv  # noqa: E402

HEADING = np.array([0.0, -1.0])


def action(keys):
    x = z = 0.0
    if "d" in keys:
        x += 1
    if "a" in keys:
        x -= 1
    if "s" in keys:
        z += 1
    if "w" in keys:
        z -= 1
    return np.array([x, z, float("jump" in keys), float("crouch" in keys), float("spin" in keys)], np.float32)


def simulate(capture, level=None, variant=None, library=None, physics=None):
    config = COURSES[capture["course"]]
    level = Path(level) if level else ROOT / "levels" / config[3]
    variant = variant or config[4]
    document = None
    if physics is not None:
        import tempfile
        document = json.loads(level.read_text(encoding="utf-8-sig"))
        document["player_physics"] = physics(document.get("player_physics") or {})
        directory = tempfile.TemporaryDirectory()
        level = Path(directory.name) / "level.json"
        level.write_text(json.dumps(document), encoding="utf-8")
    rows = []
    with BatchEnv(level, variant=variant, library=library) as env:
        env.reset(0)
        start = np.array(env.state()["position"]) * 100
        for sample in capture["samples"]:
            env.step(action(sample["keys"])[None])
            state = env.state()
            rows.append(np.array(state["position"]) * 100 - start)
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--level", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--physics", help="JSON merged into the level's player_physics")
    parser.add_argument("--galaxy", action="store_true", help="Merge the figures of tools/galaxy_responses.py")
    parser.add_argument("--from", dest="first", type=int, default=0)
    parser.add_argument("--to", dest="last", type=int, default=10 ** 6)
    args = parser.parse_args()
    capture = json.loads(args.capture.read_text(encoding="utf-8"))
    extra = json.loads(args.physics) if args.physics else None
    if args.galaxy:
        from galaxy_responses import COURSE_RESPONSES
        extra = {**COURSE_RESPONSES, **(extra or {})}
    ours = simulate(capture, args.level, args.variant, args.library,
                    (lambda base: {**base, **extra}) if extra else None)
    # The simulator settles onto the floor while Mario idles: measure from there.
    idle = next((i for i, sample in enumerate(capture["samples"]) if sample["keys"]), 1)
    ours = ours - ours[max(idle - 1, 0)]
    print("decision keys             dolphin y / h        simulator y / h")
    for i, sample in enumerate(capture["samples"][args.first:args.last], args.first):
        p = sample["position_cm"]
        # The simulator's heading is world -z for `w`, like the capture's camera-relative forward.
        q = ours[i]
        print(f"{i:4d} {','.join(sample['keys']):18s} {p[1]:8.1f} {math.hypot(p[0], p[2]):8.1f}   "
              f"{q[1]:8.1f} {math.hypot(q[0], q[2]):8.1f}")


if __name__ == "__main__":
    main()
