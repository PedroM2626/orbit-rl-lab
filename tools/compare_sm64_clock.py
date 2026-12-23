"""Compare the simulator with libsm64 all over the moving Tick Tock Clock of Super Mario 64.

  python tools/compare_sm64_clock.py --variant star_01_slow --starts 400 --seed 1 [--json REPORT.json] [--worst 10]

Both characters are put at rest on a random floor, of the static course or of a moving mechanism, and get the same
random buttons for two seconds: a stick that changes, jumps held for 1 to 20 controls and presses of Z and B. The
mechanisms of both follow the simulator's ported clock, which `mario_rl.reference` hands to libsm64. The report says
how far apart they are after 1 to 60 controls, and which of the game's actions the first centimetre of every
divergence came from.

libsm64 carries nobody on a treadmill, and has no coins, enemies or death planes that warp, so a run ends where the
simulator's does. It is one world per process; `--part I/N` splits the starts between processes.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
from mario_rl.kinematics import NativeKinematics
from mario_rl.reference import SM64Reference, _rotation
from sm64_responses import APPROXIMATIONS

AFTER = (1, 3, 5, 8, 15, 30, 60)
# libsm64 starts him spinning, and he forgets a stop, or a fall that squeezed him, only after a while: he must have
# stood still for so many controls, within so many.
SETTLE = (35, 110)
OFF = 0.01  # metres
IDLE = 0x0C400201
STAND = 0.45  # the simulator's position is this far above the feet


def action_names(reference):
    """The names of the game's actions by number, from the checkout libsm64 was built from."""
    header = reference.library_path.parents[1] / "src/decomp/include/sm64.h"
    found = re.findall(r"^#define\s+ACT_(\w+)\s+0x([0-9A-Fa-f]{8})", header.read_text(), re.M)
    return {int(number, 16): name for name, number in found}


def buttons_for(rng):
    """Two seconds of random buttons that begin with the stick, which turns both the same way."""
    out = np.zeros((AFTER[-1], 5), np.float32)
    angle, strength, jump, crouch = rng.uniform(0, math.tau), 1.0, 0, 0
    for i, row in enumerate(out):
        if i > 3 and rng.random() < 0.12:
            angle += rng.gauss(0, 1.2) if rng.random() < 0.8 else math.pi
            strength = rng.choice([1.0, 1.0, 1.0, 1.0, 0.7, 0.4, 0.0])
        jump = jump - 1 if jump else rng.choice([1, 2, 4, 8, 14, 20]) if i > 1 and rng.random() < 0.10 else 0
        crouch = crouch - 1 if crouch else rng.choice([1, 2, 6, 15]) if i > 1 and rng.random() < 0.03 else 0
        row[:] = strength * math.cos(angle), strength * math.sin(angle), jump > 0, crouch > 0, 0
    return out


def presses_of_b(rng, out):
    """Adds the punches, kicks, dives and slide kicks of button B."""
    left = 0
    for i, row in enumerate(out):
        left = left - 1 if left else rng.choice([1, 2, 6]) if i > 1 and rng.random() < 0.05 else 0
        row[4] = left > 0
    return out


class Floors:
    """Random points on the floors, where the mechanisms stand now."""

    def __init__(self, reference):
        level, variant, self.items = reference.level, reference.variant, []
        for mesh in level["meshes"]:
            if mesh.get("variants") and variant not in mesh["variants"]:
                continue
            motion = (mesh.get("motion") or {}).get("ttc") or {}
            if motion.get("actor") == "treadmill":
                continue
            labels = mesh.get("surfaces") or [""] * len(mesh["triangles"])
            safe = [ids for ids, label in zip(mesh["triangles"], labels) if "DEATH" not in label]
            if not safe:
                continue
            corners = np.asarray(mesh["vertices"], float)[np.asarray(safe)]
            self.items.append((mesh, motion.get("actor", "course"), corners))

    def pick(self, rng, poses):
        # Half the starts on the course, the other half on a mechanism of any kind.
        kinds = sorted({kind for _, kind, _ in self.items} - {"course"})
        kind = "course" if rng.random() < 0.5 or not kinds else rng.choice(kinds)
        mesh, _, corners = rng.choice([item for item in self.items if item[1] == kind])
        position, rotation = poses.get(mesh["id"], (np.asarray(mesh.get("position", [0, 0, 0]), float),
                                                    _rotation(mesh.get("rotation", [0, 0, 0]))))
        world = corners @ np.asarray(rotation).T + position
        normals = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
        area = np.linalg.norm(normals, axis=1)
        floors = np.where(normals[:, 1] > 0.8 * np.maximum(area, 1e-9), area, 0)
        if not floors.any():
            return None
        a, b, c = world[rng.choices(range(len(floors)), floors)[0]]
        u, v = sorted((rng.random(), rng.random()))
        return kind, a * u + b * (v - u) + c * (1 - v)


def main():
    import random

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/tick_tock_clock_original.json")
    parser.add_argument("--variant", default="star_01_slow")
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--starts", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--worst", type=int, default=0)
    parser.add_argument("--trace", type=int, nargs="*", default=[], help="print every control of these starts")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--approximation", action="store_true",
                        help="the simulator's older rules instead of the ported Mario (n64_body), without button B")
    args = parser.parse_args()
    part, parts = (int(number) for number in args.part.split("/"))
    level = json.loads(args.level.read_text(encoding="utf8"))
    for key in ("collectibles", "enemies", "goals", "switches", "breakables", "water"):
        level.pop(key, None)
    level["max_steps"] = 1_000_000_000
    if not args.approximation:
        physics = {key: value for key, value in level["player_physics"].items() if key not in APPROXIMATIONS}
        level["player_physics"] = {**physics, "n64_body": True, "n64_like_libsm64": True}
    for variant in level["variants"]:
        variant.pop("goal_star", None)
    rows, causes, stood = [], collections.Counter(), collections.defaultdict(list)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "level.json"
        path.write_text(json.dumps(level), encoding="utf8")
        neutral = np.zeros(5, np.float32)
        with SM64Reference(path, args.rom, args.variant) as reference, \
                BatchEnv(path, variant=args.variant, library=args.library, seed=0) as env:
            env.reset(seed=0)
            names, floors, clock = action_names(reference), Floors(reference), NativeKinematics(env)
            meshes = [level["meshes"][index]["id"] for index in clock.indices]

            def apart():
                poses = reference.motion_poses()
                here = clock.motion_poses(np.empty((1, len(meshes), 7), np.float32))[0]
                return any(np.abs(poses[name][0] - pose[:3]).max() > 1e-3 for name, pose in zip(meshes, here))

            def revive():
                """Undo his death. The control that ends an episode may leave the mechanisms where they were."""
                env.follow(level["spawn"]["position"], (0, 0, 0), False)
                if apart():
                    env.step(neutral[None])

            for start in range(args.starts):
                rng = random.Random(f"{args.seed}/{start}")
                if start % parts != part:
                    continue
                if apart():
                    raise SystemExit("The two clocks have come apart")
                picked = floors.pick(rng, reference.motion_poses())
                if picked is None:
                    continue
                kind, point = picked
                try:
                    reference.respawn({"position": (point + [0, 0.56, 0]).tolist(), "yaw": 0})
                except RuntimeError:  # no floor below
                    continue
                env.follow(point + [0, STAND + 0.01, 0], (0, 0, 0), False)
                idle = 0
                for _ in range(SETTLE[1]):
                    truth = reference.tick(neutral)
                    env.step(neutral[None])
                    if env.terminated[0]:
                        revive()
                    idle = idle + 1 if truth["action"] == IDLE else 0
                    if idle >= SETTLE[0]:
                        break
                else:
                    continue
                # Both stood there a while and were carried; what that alone put between them is counted apart.
                gap = np.subtract(env.state(0)["position"], np.add(truth["position"], [0, STAND, 0]))
                stood[kind].append(float(np.linalg.norm(gap)))
                if stood[kind][-1] > 0.3 or not env.state(0)["grounded"]:
                    continue
                env.follow(np.add(truth["position"], [0, STAND, 0]), (0, 0, 0), True)
                before, gaps, first = names.get(truth["action"], "?"), [], None
                pressed = buttons_for(rng)
                if not args.approximation:
                    pressed = presses_of_b(random.Random(f"{args.seed}/{start}/b"), pressed)
                for control, buttons in enumerate(pressed):
                    mirrored = buttons.copy()
                    mirrored[:2] *= -1
                    truth = reference.tick(mirrored)
                    env.step(buttons[None])
                    if env.terminated[0] or env.truncated[0]:
                        revive()
                        break
                    state = env.state(0)
                    after = names.get(truth["action"], hex(truth["action"]))
                    gap = np.subtract(state["position"], np.add(truth["position"], [0, STAND, 0]))
                    gaps.append(float(np.linalg.norm(gap)))
                    if start in args.trace:
                        here = state.get("n64_mario", {}).get("action")
                        print(control + 1, buttons.round(2).tolist(), after, names.get(here, here), np.round(truth["position"], 4).tolist(),
                              np.round(gap, 4).tolist(), np.round(truth["velocity"], 3).tolist(),
                              np.round(state["velocity"], 3).tolist(), state["grounded"])
                    if first is None and gaps[-1] > OFF:
                        first = (control + 1, before, after, round(gaps[-1], 4))
                    before = after
                rows.append({"start": start, "on": kind, "gaps": gaps, "first": first})
                if first:
                    causes[(first[1], first[2])] += 1
    table = {after: [row["gaps"][after - 1] for row in rows if len(row["gaps"]) >= after] for after in AFTER}
    report = {"variant": args.variant, "seed": args.seed, "starts": len(rows),
              "median_m": {after: round(float(np.median(v)), 5) for after, v in table.items() if v},
              "p90_m": {after: round(float(np.percentile(v, 90)), 4) for after, v in table.items() if v},
              "within_1_cm": {after: round(float(np.mean(np.less(v, OFF))), 3) for after, v in table.items() if v},
              "first_divergence": {" -> ".join(names): count for names, count in causes.most_common()}}
    by_kind = collections.defaultdict(list)
    for row in rows:
        by_kind[row["on"]].append(row["first"] is None)
    report["never_1_cm_apart_by_floor"] = {kind: [sum(kept), len(kept)] for kind, kept in sorted(by_kind.items())}
    report["apart_after_standing_m"] = {kind: {"median": round(float(np.median(v)), 4), "over_0.3": sum(
        gap > 0.3 for gap in v), "starts": len(v)} for kind, v in sorted(stood.items())}
    if args.json:
        args.json.write_text(json.dumps({**report, "rows": [{k: v for k, v in row.items() if k != "gaps"}
                                                            for row in rows]}, indent=1) + "\n", encoding="utf8")
    print(json.dumps(report, indent=1))
    for row in sorted((r for r in rows if r["first"]), key=lambda r: -r["first"][3])[:args.worst]:
        print(row["start"], row["on"], *row["first"])


if __name__ == "__main__":
    main()
