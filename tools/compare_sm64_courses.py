"""How long does each imported Mario 64 course stay with libsm64?

Seeded controls from the start go to libsm64 and to the simulator on each course's
collision: with the course as it ships, with the simulator's default player ("default":
no player figures, no optional responses, gravity 25 m/s^2) and with the game's own Mario
("body": `n64_body`, told to differ from the cartridge where libsm64 does). A run is
followed until the two are a given distance apart, so a larger total is closer.

The two sides are made comparable first: no water, courses with seesaws or platforms that
wait for Mario held still, surfaces with
their force parameter and slide courses with the slide terrain, none of which the
reference adapter does by itself. Death-plane warps, objects and mission rules are
not on the original side. This is not a measure of how faithful a whole course is.

  python tools/compare_sm64_courses.py --output report.json [--library DLL] [--only IDS...]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from benchmark_metadata import digest
from mario_rl import BatchEnv
from mario_rl.env import _find_library
import mario_rl.reference as reference_module
from sm64_responses import APPROXIMATIONS

TERRAIN_SLIDE = 6
CONTROLS = 450
SETTLE = 120
LIMITS = (0.1, 0.5, 2.0)
CONFIGS = ("default", "shipped", "body")
# The Dire, Dire Docks start is 77 m up in the water; without water both sides would
# only compare the fall, so this course starts on the floor under it.
FLOOR_STARTS = {"sm64_ddd_static": -46.07 + 0.55}


def courses():
    return sorted((ROOT / "levels").glob("sm64_*.json"))


def controls_for(seed, count=CONTROLS):
    """Held stick segments with the jumps a player strings together."""
    random = np.random.default_rng(seed)
    out = np.zeros((count, 5), np.float32)
    at, angle = 0, random.uniform(0, 2 * np.pi)
    while at < count:
        length = int(random.integers(10, 50))
        angle += random.normal(0, 0.9) if random.random() < 0.85 else np.pi
        strength = random.choice([1.0, 1.0, 1.0, 0.7, 0.4, 0.0])
        end = min(count, at + length)
        out[at:end, 0], out[at:end, 1] = strength * np.cos(angle), strength * np.sin(angle)
        move = random.choice(["none", "none", "jump", "jump", "double", "long", "backflip", "pound"])
        start = at + int(random.integers(2, max(3, length - 2)))

        def press(button, first, held):
            out[first:min(count, first + held), button] = 1

        if move == "jump":
            press(2, start, int(random.integers(1, 20)))
        elif move == "double":
            held = int(random.integers(3, 14))
            press(2, start, held)
            press(2, start + 22, held)
        elif move == "long":
            press(3, start, 4)
            press(2, start + 1, 3)
        elif move == "backflip":
            out[at:min(count, start + 4), :2] = 0
            press(3, start, 4)
            press(2, start + 2, 8)
        elif move == "pound":
            press(2, start, 6)
            press(3, start + 8, 3)
        at = end
    return out


def comparable(document, course):
    """The course as both sides can run it, with its start."""
    document = {key: value for key, value in document.items() if key != "water"}
    for key in ("meshes", "platforms"):
        if any(motion.get("kind") == "seesaw" or "sm64" in motion or "trigger_delay" in motion
               for motion in (item.get("motion") or {} for item in document.get(key, []))):
            document[key] = [{k: v for k, v in item.items() if k != "motion"} for item in document[key]]
    variant = document.get("default_variant", "")
    spawn = next((item.get("spawn") for item in document.get("variants", [])
                  if item["id"] == variant), None) or document["spawn"]
    position = list(spawn["position"])
    position[1] = FLOOR_STARTS.get(course, position[1])
    # libsm64 starts facing +z whatever the level's spawn yaw says.
    document["spawn"] = {"position": position, "yaw": 0.0}
    document["variants"] = [{k: v for k, v in item.items() if k not in ("spawn", "spawn_waypoint")}
                            for item in document.get("variants", [])]
    return document, variant


def configured(document, config):
    if config == "shipped":
        return document
    if config == "body":
        physics = {key: value for key, value in (document.get("player_physics") or {}).items() if key not in APPROXIMATIONS}
        return {**document, "player_physics": {**physics, "n64_body": True, "n64_like_libsm64": True}}
    plain = {key: value for key, value in document.items() if key != "player_physics"}
    return {**plain, "gravity": {"mode": "uniform", "vector": [0, -25, 0]}}


def load_surfaces_with(slide):
    """Make the adapter keep each triangle's force parameter and the slide terrain."""
    plain = reference_module._surfaces

    def surfaces(level, variant, source, **options):
        forces, meshes = [], []
        for mesh in level.get("meshes", []):
            if mesh.get("variants") and variant not in mesh["variants"]:
                meshes.append(mesh)
                continue
            labels = mesh.get("surfaces") or ["SURFACE_DEFAULT"] * len(mesh["triangles"])
            forces.extend(int(label.partition("@")[2] or 0) for label in labels)
            meshes.append({**mesh, "surfaces": [label.partition("@")[0] for label in labels]})
        result = plain({**level, "meshes": meshes}, variant, source, **options)
        for index, surface in enumerate(result):
            if index < len(forces):
                surface.force = int(np.array(forces[index] & 0xFFFF, np.uint16).astype(np.int16))
            if slide:
                surface.terrain = TERRAIN_SLIDE
        return result

    reference_module._surfaces = surfaces


def compare(course, library, rom, seeds):
    """One course in its own process, as libsm64 keeps global state."""
    source = json.loads((ROOT / f"levels/{course}.json").read_text(encoding="utf-8-sig"))
    load_surfaces_with(source.get("terrain") == "slide")
    base, variant = comparable(source, course)
    rows = []
    with TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        level = temporary / "level.json"
        level.write_text(json.dumps(base), encoding="utf-8")
        with reference_module.SM64Reference(level, rom, variant) as reference:
            neutral = np.zeros((1, 5), np.float32)
            for seed in range(seeds):
                reference.reset()
                for _ in range(SETTLE):
                    start = reference.tick(neutral[0])
                # libsm64 rounds the start; begin the simulator where it settled.
                position = list(base["spawn"]["position"])
                position[0], position[2] = start["position"][0], start["position"][2]
                row = {}
                envs, starts, gaps = {}, {}, {}
                for config in CONFIGS:
                    aligned = temporary / f"{config}.json"
                    aligned.write_text(json.dumps({**configured(base, config),
                                                   "spawn": {"position": position, "yaw": 0.0}}), encoding="utf-8")
                    envs[config] = BatchEnv(aligned, variant=variant, library=library)
                    for _ in range(SETTLE):
                        envs[config].step(neutral)
                    starts[config] = envs[config].state()
                    gaps[config] = []
                for control in controls_for(seed):
                    mirrored = control.copy()
                    mirrored[:2] *= -1
                    truth = reference.tick(mirrored)
                    for config, env in envs.items():
                        if env.terminated.any() or env.truncated.any():
                            continue
                        env.step(control[None, :])
                        gaps[config].append(float(np.linalg.norm(
                            np.subtract(env.state()["position"], starts[config]["position"])
                            - np.subtract(truth["position"], start["position"]))))
                for config, env in envs.items():
                    env.close()
                    row[config] = {str(limit): next((i for i, gap in enumerate(gaps[config]) if gap > limit),
                                                    len(gaps[config])) for limit in LIMITS}
                    row[config]["end"] = len(gaps[config])
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--only", nargs="+", choices=[path.stem for path in courses()])
    parser.add_argument("--course", help=argparse.SUPPRESS)
    args = parser.parse_args()
    library = _find_library(args.library).resolve()
    if args.course:
        args.output.write_text(json.dumps(compare(args.course, library, args.rom, args.seeds)), encoding="utf-8")
        return
    report = {
        "kind": "sm64_course_following", "seeds": args.seeds, "controls_per_seed": CONTROLS,
        "native_library_sha256": digest(library), "limits_metres": LIMITS,
        "meaning": "Controls followed before the simulator and libsm64 are the limit apart, summed over the seeds.",
        "courses": {},
    }
    for path in courses():
        if args.only and path.stem not in args.only:
            continue
        with TemporaryDirectory() as temporary:
            part = Path(temporary) / "rows.json"
            run = subprocess.run([sys.executable, __file__, "--output", str(part), "--course", path.stem,
                                  "--library", str(library), "--rom", str(args.rom), "--seeds", str(args.seeds)],
                                 capture_output=True, text=True)
            if run.returncode:
                raise SystemExit(f"{path.stem}: {run.stderr.strip().splitlines()[-1]}")
            rows = json.loads(part.read_text(encoding="utf-8"))
        entry = {"level_sha256": digest(path)}
        entry.update({config: {str(limit): sum(row[config][str(limit)] for row in rows) for limit in LIMITS}
                      for config in CONFIGS})
        entry["body_never_0.1_m_apart"] = [sum(row["body"]["0.1"] == row["body"]["end"] for row in rows), len(rows)]
        pairs = [(row["default"]["0.5"], row["shipped"]["0.5"]) for row in rows]
        entry["seeds_followed_0.5"] = {"shipped_longer": sum(b > a for a, b in pairs),
                                       "shipped_shorter": sum(b < a for a, b in pairs),
                                       "equal": sum(a == b for a, b in pairs)}
        report["courses"][path.stem] = entry
        print(path.stem, json.dumps(entry["seeds_followed_0.5"]), entry["default"]["0.5"], "->",
              entry["shipped"]["0.5"], "->", entry["body"]["0.5"], entry["body_never_0.1_m_apart"], flush=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
