"""Join stages of any imported game into one course.

The stages stand side by side. At the end of each one a link takes the character to the start of the next: a launch
star for the Galaxy body (spin on it), a warp for the others. The goal of the last stage ends the course. One body is
used from start to end, the one of the stage given by `--body`.

    python tools/join_stages.py --output levels/joined/mix_original.json \
        sm64_ccm_slide_original.json sms_rico_ex1_original.json:main twisty_trials_original.json:spinning_spinning

A course made of levels imported from local discs holds game data: keep the `_original.json` ending, which Git ignores.
Nothing here shows that a course can be finished with the chosen body.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAP = 80.0  # metres between two stages
PAD = 35.0  # how far a stage's own gravity and floor of no return reach past it: less than half the gap
OBJECTS = ["meshes", "platforms", "collectibles", "enemies", "ds_enemy_spawners", "hazards", "breakables", "switches",
           "switch_areas", "flip_panel_groups", "signal_logic", "launchers", "gravity_roads", "gravity_fields", "hearts",
           "poles", "water", "warps", "cannons", "refills", "throwers", "plane_areas", "camera_path"]
# What belongs to the character or to the whole level: taken from the stage that gives the body.
BODY = ["physics_profile", "player_physics", "fludd", "yoshi", "character", "powerups", "terrain", "sunshine_slip",
        "sunshine_dive", "sunshine_step_down", "sunshine_pole", "sunshine_swim", "ds_measured_clock", "game"]
# Of an object, by their path of keys: every point of the world. Offsets, axes, directions and sizes stay.
POINTS = {("position",), ("center",), ("region_center",), ("end",), ("destination",), ("tag_position",), ("path",),
          ("patrol",), ("motion", "path"), ("follow", "motion", "path"), ("electric_rail", "path"),
          ("electric_rail", "posts"), ("electric_rail", "gravity_origin"), ("lava_prominence", "path"),
          ("lava_prominence", "rail_frames"), ("galaxy_actor", "rail"), ("panels", "position"), ("motion", "normal_lift", "nodes", "position"),
          ("motion", "rail_block", "nodes", "position"), ("motion", "ride_cloud", "rail", "nodes", "position")}
SIGNALS = {("input",), ("output",)}  # of signal_logic; elsewhere every key that ends in "signal"
ANYONE = {"coin", "red_coin", "purple_coin", "blue_coin", "one_up", "life_up"}  # items every body takes
DS_ACTORS = ("ds_amp", "ds_thrower", "ds_flame")  # enemies only the DS body can meet
STEP = 16.0  # offsets are whole steps, so that moving a stage rounds its coordinates as little as possible
STARS = ("star", "grand_star", "finish")


def shifted(value, offset):
    if value is None:
        return None
    if value and isinstance(value[0], (list, tuple)):
        return [shifted(v, offset) for v in value]
    return [float(a + b) for a, b in zip(value, offset)]


def place(kind, item, offset, prefix, keys=()):
    """A copy of one object moved by `offset`, its names and signals told apart from other stages' by `prefix`."""
    if isinstance(item, list):
        return [place(kind, v, offset, prefix, keys) for v in item]
    if not isinstance(item, dict):
        return item
    out = {}
    for key, value in item.items():
        at = (*keys, key)
        if key in ("vertices", "triangles", "surfaces", "metadata"):  # a mesh's are its own; water's are the world's
            out[key] = shifted(value, offset) if (kind, key) == ("water", "vertices") else value
        elif at in POINTS:
            out[key] = shifted(value, offset)
        elif isinstance(value, str) and (at == ("id",) or at == ("spawn", "source") or key == "signal"
                                         or key.endswith("_signal") or (kind == "signal_logic" and at in SIGNALS)):
            out[key] = prefix + value
        elif at in (("variants",), ("source",), ("motion_reference",)):
            continue
        else:
            out[key] = place(kind, value, offset, prefix, at)
    if not keys and kind == "meshes":
        out.setdefault("position", shifted([0.0, 0.0, 0.0], offset))
    if not keys and kind == "gravity_fields" and "center" not in item:
        out["center"] = shifted([0.0, 0.0, 0.0], offset)
    return out


def euler_matrix(r):
    """Rotation matrix of XYZ Euler angles, as the simulator composes them."""
    (cx, cy, cz), (sx, sy, sz) = ([f(a) for a in r] for f in (math.cos, math.sin))
    return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))


def extent(objects, points):
    """Axis-aligned box of what a stage has, with the ways its parts move along."""
    points = [np.asarray(p, float) for p in points]
    for mesh in objects["meshes"]:
        if mesh.get("vertices"):
            v = np.asarray(mesh["vertices"], float) @ euler_matrix(mesh.get("rotation") or [0, 0, 0]).T
            v += mesh.get("position", [0, 0, 0])
            points += [v.min(0), v.max(0)]
        points += [np.asarray(p, float) for p in (mesh.get("motion") or {}).get("path") or []]
    for kind in ("platforms", "collectibles", "enemies", "breakables", "poles", "launchers"):
        for o in objects[kind]:
            half = np.linalg.norm(o.get("size") or [0, 0, 0]) / 2
            points += [np.asarray(o["position"], float) - half, np.asarray(o["position"], float) + half]
    return np.min(points, axis=0), np.max(points, axis=0)


def stage(level, variant_id):
    """One mission of a level: its variant, the objects present in it, where it starts and its goal."""
    variants = level.get("variants") or [{"id": level.get("default_variant", "")}]
    variant_id = variant_id or level.get("default_variant") or variants[0]["id"]
    variant = next((v for v in variants if v["id"] == variant_id), None)
    if variant is None:
        raise ValueError(f"{level.get('id')} has no variant {variant_id}")

    def here(items):
        return [o for o in items or [] if not o.get("variants") or variant_id in o["variants"]]
    objects = {kind: here(level.get(kind)) for kind in OBJECTS}
    spawn = variant.get("spawn") or level["spawn"]
    if variant.get("spawn_waypoint"):
        spawn = dict(spawn, position=next(w["position"] for w in level["waypoints"] if w["id"] == variant["spawn_waypoint"]))
    stars = [c for c in objects["collectibles"] if c["kind"] in STARS]
    goal = next((c for c in stars if c["id"] == variant.get("goal_star")), stars[0] if stars else None)
    if goal is None:
        raise ValueError(f"{level.get('id')}:{variant_id} has no star to end at")
    # Other stars would only distract; the goal becomes a link.
    objects["collectibles"] = [c for c in objects["collectibles"] if c["kind"] not in STARS]
    return variant, objects, spawn, goal


def fit(objects, level, body, yoshi, fludd):
    """Leaves out what the chosen body cannot meet, and says what that was."""
    profile, notes = body.get("physics_profile"), []

    def usable(kind):
        if kind in ANYONE:
            return True
        if kind.startswith("nozzle_"):
            return profile == "sunshine" and fludd
        if kind == "yoshi_egg":
            return profile == "galaxy" and yoshi
        return level.get("physics_profile") == profile
    gone = sorted({c["kind"] for c in objects["collectibles"] if not usable(c["kind"])})
    objects["collectibles"] = [c for c in objects["collectibles"] if usable(c["kind"])]
    if gone:
        notes.append("items left out: " + ", ".join(gone))
    if profile != "mario64_ds":
        kept = [e for e in objects["enemies"] if e["kind"] not in DS_ACTORS]
        if kept != objects["enemies"] or objects["ds_enemy_spawners"]:
            notes.append("enemies with DS rules left out")
        objects["enemies"], objects["ds_enemy_spawners"] = kept, []
    return notes


def lost(level, body, variant):
    """What a stage had that a joined course cannot keep."""
    notes = []
    if level.get("physics_profile") != body.get("physics_profile"):
        notes.append(f"made for the {level.get('physics_profile')} body")
    if level.get("terrain") == "slide" and body.get("terrain") != "slide":
        notes.append("its floors no longer slide by themselves")
    if level.get("fludd") and not body.get("fludd"):
        notes.append("no FLUDD here")
    if level.get("clones"):
        notes.append("chasing clones left out")
    if level.get("waypoints"):
        notes.append("waypoints left out")
    if variant.get("time_scale", 1.0) != 1.0:
        notes.append("its own clock speed left out")
    return notes


def join(stages, name="Joined course", identifier="joined_original", body=0):
    """`stages`: (level, variant id) in order. Returns the joined level and what each stage lost."""
    if len(stages) < 2:
        raise ValueError("Choose at least two stages")
    if not 0 <= body < len(stages):
        raise ValueError("The body must come from one of the stages")
    giver = stages[body][0]
    profile = giver.get("physics_profile")
    fields = any(o.get("gravity_fields") for o, _ in stages)
    own = stage(giver, stages[body][1])[0]
    allowed = (giver.get("fludd") or {}).get("variants")
    fludd = bool(giver.get("fludd")) and (not allowed or own["id"] in allowed)  # some visits have none
    parts = [stage(*s) for s in stages]
    left = [fit(p[1], level, giver, bool(giver.get("yoshi")), fludd) for p, (level, _) in zip(parts, stages)]
    if any(p[1]["platforms"] for p in parts) and any((giver.get("player_physics") or {}).get(k) for k in ("n64_body", "sun_body")):
        raise ValueError("This body moves over meshes alone, and one of the stages is built of platforms")
    spans = [extent(p[1], [p[2]["position"], p[3]["position"]]) for p in parts]
    gravity = copy.deepcopy(giver.get("gravity") or {"mode": "uniform", "vector": [0, -28, 0]})
    pull = [float(x) for x in gravity.get("vector", [0, -28, 0])]
    out = {kind: [] for kind in OBJECTS}
    starts, goals, notes, floors, boxes, steps = [], [], [], [], [], 0
    cursor = -sum(hi[0] - lo[0] + GAP for lo, hi in spans) / 2  # around the origin, where numbers are finest
    for index, (level, _) in enumerate(stages):
        variant, objects, spawn, goal = parts[index]
        prefix = f"s{index + 1}_"
        lo, hi = spans[index]
        offset = np.array([math.ceil((cursor - lo[0]) / STEP), round(-spawn["position"][1] / STEP), round(-spawn["position"][2] / STEP)]) * STEP
        cursor = float(hi[0] + offset[0]) + GAP
        for kind, items in objects.items():
            out[kind] += [place(kind, o, offset, prefix) for o in items]
        middle, half = (lo + hi) / 2 + offset, (hi - lo) / 2
        # A field without limits would also act on the other stages.
        for field in out["gravity_fields"]:
            if field["id"].startswith(prefix) and field.get("region_shape") == "unlimited":
                field.update(region_shape="box", region_center=middle.tolist(), rotation=[0.0, 0.0, 0.0],
                             half_extents=(half + [PAD, 400.0, 400.0]).tolist())
        if fields and not objects["gravity_fields"]:  # or the last planet's pull would stay
            strength = float(np.linalg.norm(pull))
            out["gravity_fields"].append({
                "id": f"{prefix}gravity", "kind": "uniform", "center": middle.tolist(), "vector": pull,
                "strength": strength, "radius": 0.01, "priority": 0, "region_shape": "box", "region_center": middle.tolist(),
                "half_extents": (half + [PAD, 400.0, 400.0]).tolist(), "distance_mode": "constant"})
        floors.append(float(min((level.get("bounds") or {}).get("min", lo)[1], lo[1]) + offset[1]))
        boxes.append((lo + offset, hi + offset))
        starts.append({"position": shifted(spawn["position"], offset), "yaw": float(spawn.get("yaw", 0.0))})
        goals.append(dict(place("collectibles", goal, offset, prefix), position=shifted(goal["position"], offset)))
        steps += int(variant.get("max_steps") or level.get("max_steps") or 18000)
        notes.append({"id": level.get("id"), "name": level.get("name"), "variant": variant["id"],
                      "start": starts[-1]["position"], "end": goals[-1]["position"], "lost": lost(level, giver, variant) + left[index]})
    # Falling off a high stage ends the run at that stage's own depth, not at the lowest one's.
    for index, ((lo, hi), floor) in enumerate(zip(boxes, floors)):
        if floor > min(floors) + 1:
            out["hazards"].append({"id": f"s{index + 1}_floor_of_no_return", "kind": "kill", "rotation": [0.0, 0.0, 0.0],
                                   "position": [float((lo[0] + hi[0]) / 2), floor - 10, float((lo[2] + hi[2]) / 2)],
                                   "size": [float(hi[0] - lo[0] + 2 * PAD), 20.0, float(hi[2] - lo[2] + 400)]})
    top = max(float(hi[1]) for _, hi in boxes)
    for index, (goal, start) in enumerate(zip(goals, starts[1:])):
        link = f"link_{index + 1}_to_{index + 2}"
        if profile == "galaxy":
            a, b = np.asarray(goal["position"]), np.asarray(start["position"]) + [0, 1.5, 0]
            middle = (a + b) / 2
            middle[1] = max(a[1], b[1]) + 60
            top = max(top, float(middle[1]))
            length = np.linalg.norm(middle - a) + np.linalg.norm(b - middle)
            out["launchers"].append({"id": link, "position": goal["position"], "radius": 2.5, "charge_seconds": 0.5,
                                     "path": [a.tolist(), middle.tolist(), b.tolist()], "flight_seconds": round(min(float(length) / 60, 10.0), 2)})
        else:
            out["warps"].append({"id": link, "position": goal["position"], "radius": 2.0, "yaw": start["yaw"],
                                 "destination": start["position"]})
    out["collectibles"].append({"id": "joined_goal", "kind": "star", "position": goals[-1]["position"]})
    physics = {key: copy.deepcopy(giver[key]) for key in BODY if giver.get(key) not in (None, "")}
    if profile == "galaxy" and physics.get("player_physics") is not None:
        # Left out, the simulator falls back to a wall jump too low for the other games' shafts.
        physics["player_physics"].setdefault("wall_jump_speed", 20.0)
        physics["player_physics"].setdefault("wall_jump_horizontal", 7.2)
    if physics.get("fludd"):
        physics["fludd"].pop("variants", None)
        if not fludd:
            del physics["fludd"]
    classes = {}
    for level, _ in stages:
        classes = {**(level.get("ds_floor_classes") or {}), **classes}
    lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    level = {"schema_version": 1, "id": identifier, "name": name, "description": "Stages joined with tools/join_stages.py: "
             + ", ".join(f"{n['id']}:{n['variant']}" for n in notes), **physics,
             "spawn": starts[0], "bounds": {"min": [float(lo[0] - 60), min(floors), float(lo[2] - 200)],
                                            "max": [float(hi[0] + 60), top + 60, float(hi[2] + 200)]},
             "max_steps": steps, "default_variant": "main", "gravity": gravity, "joined": {"body": body, "stages": notes},
             "variants": [{"id": "main", "name": "Whole course", "goal_star": "joined_goal", "spawn": starts[0],
                           **({"character": own["character"]} if own.get("character") else {})}],
             **{kind: items for kind, items in out.items() if items}}
    if fields:
        gravity["retain_direction"] = True
    if classes and profile == "mario64_ds":
        level["ds_floor_classes"] = classes
    return level, notes


def write(level, destination):
    """Whole or not at all: a level is never left half written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(level, ensure_ascii=False, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        file.write(text)
    try:
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def join_files(levels, stages, name, body=0, replace=False):
    """Joins files under `levels` into levels/joined/NAME_original.json; returns its path there and the notes."""
    root = Path(levels).resolve()
    read = {}
    for item in stages:
        path = (root / item["file"]).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".json":
            raise ValueError("Stages must be levels of the levels directory")
        if path not in read:
            read[path] = json.loads(path.read_text(encoding="utf-8"))
    identifier = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:60] or "course"
    destination = root / "joined" / f"{identifier}_original.json"
    if destination.exists() and not replace:
        raise ValueError(f"There is already a joined course named {identifier}")
    level, notes = join([(read[(root / i["file"]).resolve()], i.get("variant")) for i in stages], str(name),
                        f"{identifier}_original", int(body))
    write(level, destination)
    return destination.relative_to(root).as_posix(), notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", metavar="LEVEL[:VARIANT]", help="files under levels/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--body", type=int, default=1, help="the stage whose character is used, counted from 1")
    parser.add_argument("--force", action="store_true", help="replace the output")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; use --force to replace it")
    stages = []
    for item in args.stages:
        file, _, variant = item.partition(":")
        stages.append((json.loads((ROOT / "levels" / file).read_text(encoding="utf-8")), variant))
    level, notes = join(stages, args.name or args.output.stem, args.output.stem, args.body - 1)
    write(level, args.output)
    for note in notes:
        print(f"{note['id']}:{note['variant']}", "; ".join(note["lost"]) or "complete")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
