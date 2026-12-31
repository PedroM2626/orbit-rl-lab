"""Draft of one course made of four: Sweet Sweet, Center of the Universe, TTC (N64, fast clock), rico_ex1.

The sections stand side by side. A launch star at the end of each one sends Mario to the start of the
next, and the Shine at the end of the last is the goal. It reads levels imported from local discs, so the
output holds game data and its name ends in `_original.json`, which Git ignores.

A level has one physics profile, so the whole course uses the Galaxy Mario of Center of the Universe.
`--calibrated` takes Sweet Sweet and Center, with their character, from the private levels calibrated against the
real games, and puts the electric rails and lava prominences in their places: the first version of the course, on
which the results of December 2026 were made, leaves their paths where they were before the sections were moved.
Nothing here was checked for being completable.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from join_stages import place

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "levels/supreme_challenge_original.json"
CALIBRATED = ROOT / "levels/supreme_challenge_calibrated_original.json"
CALIBRATED_SOURCES = {"sweet_sweet": "local_assets/petari_train/sweet_sweet/sweet_sweet_retail.json",
                      "center": "local_assets/petari_train/center/center_plane.json"}
SECTIONS = [  # (name, level file, variant)
    ("sweet_sweet", "sweet_sweet_original.json", "scenario_1"),
    ("center", "center_of_the_universe_original.json", "course_before_bowser"),
    ("ttc_n64_fast", "tick_tock_clock_original.json", "star_04_fast"),
    ("rico_ex1", "sms_rico_ex1_original.json", "main"),
]
GAP = 80.0  # metres between two sections
OBJECTS = ["meshes", "platforms", "collectibles", "enemies", "hazards", "breakables", "switches", "switch_areas",
           "signal_logic", "launchers", "gravity_roads", "gravity_fields", "hearts", "poles"]


def euler_matrix(r):
    """Rotation matrix of XYZ Euler angles, as the simulator composes them."""
    cx, cy, cz = (math.cos(a) for a in r)
    sx, sy, sz = (math.sin(a) for a in r)
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return x @ y @ z


def extent(objects):
    """Axis-aligned box of everything placed in a section."""
    points = []
    for mesh in objects.get("meshes", []):
        v = np.asarray(mesh["vertices"], float) @ euler_matrix(mesh.get("rotation", [0, 0, 0])).T
        v += mesh.get("position", [0, 0, 0])
        points += [v.min(0), v.max(0)]
        for p in (mesh.get("motion") or {}).get("path", []):
            points.append(np.asarray(p, float))
    for key, items in objects.items():
        for o in items:
            if key != "meshes" and "position" in o:
                half = np.linalg.norm(o.get("size", [0, 0, 0])) / 2
                points += [np.asarray(o["position"], float) - half, np.asarray(o["position"], float) + half]
    return np.min(points, axis=0), np.max(points, axis=0)


def add(point, offset):
    return [float(a + b) for a, b in zip(point, offset)]


def move(o, offset):
    """Shift one object, with every absolute point it carries."""
    for key in ("position", "center", "region_center", "end"):
        if o.get(key) is not None:
            o[key] = add(o[key], offset)
    for key in ("path", "patrol"):
        if o.get(key):
            o[key] = [add(p, offset) for p in o[key]]
    for motion in (o.get("motion"), (o.get("follow") or {}).get("motion")):
        if not motion:
            continue
        if motion.get("path"):
            motion["path"] = [add(p, offset) for p in motion["path"]]
        for rail in ("normal_lift", "rail_block"):
            for node in (motion.get(rail) or {}).get("nodes", []):
                node["position"] = add(node["position"], offset)


def build(calibrated=False):
    kinds = OBJECTS + ["plane_areas", "camera_path"] * calibrated
    out = {key: [] for key in kinds}
    starts, ends, cursor, physics = [], [], 0.0, None
    bounds_lo, bounds_hi = np.full(3, np.inf), np.full(3, -np.inf)
    for name, file, variant_id in SECTIONS:
        level = json.loads((ROOT / "levels" / file).read_text(encoding="utf-8"))
        variant = next(v for v in level["variants"] if v["id"] == variant_id)
        if name == "center":
            physics = dict(level["player_physics"])
            # Center of the Universe omits wall-jump fields, falling back to Orbit's 12 m/s
            # placeholder (2.22 m under Galaxy's 1.157x air gravity), which leaves TTC's and
            # Rico Ex1's 11 m wall-kick shafts unclimbable. Match SM64's 6.18 m wall-kick height.
            physics.setdefault("wall_jump_speed", 20.0)
            physics.setdefault("wall_jump_horizontal", 7.2)
        goal = next(c for c in level["collectibles"] if c["id"] == variant["goal_star"])
        spawn = variant.get("spawn") or level["spawn"]
        objects = {}
        for key in OBJECTS:
            kept = [o for o in level.get(key, []) if not o.get("variants") or variant_id in o["variants"]]
            if key == "collectibles":  # other stars would only distract; the goal is added back below
                kept = [o for o in kept if o["kind"] not in ("star", "grand_star", "finish")]
            if key == "gravity_fields":  # a field without limits would also act on the other sections
                kept = [o for o in kept if o.get("region_shape") != "unlimited"]
            objects[key] = kept
        for mesh in objects["meshes"]:  # a mesh without one sits at the origin, and must move with the rest
            mesh.setdefault("position", [0.0, 0.0, 0.0])
        lo, hi = extent(dict(objects, markers=[{"position": goal["position"]}, {"position": spawn["position"]}]))
        if calibrated and name in CALIBRATED_SOURCES:
            # The sections stay where the first version has them, so that its routes keep their places.
            newer = json.loads((ROOT / CALIBRATED_SOURCES[name]).read_text(encoding="utf-8"))
            objects = {key: [o for o in newer.get(key, []) if not o.get("variants") or variant_id in o["variants"]]
                       for key in kinds}
            objects["collectibles"] = [o for o in objects["collectibles"] if o["kind"] not in ("star", "grand_star", "finish")]
            objects["gravity_fields"] = [o for o in objects["gravity_fields"] if o.get("region_shape") != "unlimited"]
            if name == "center":
                physics = {**newer["player_physics"], "wall_jump_speed": physics["wall_jump_speed"],
                           "wall_jump_horizontal": physics["wall_jump_horizontal"]}
        offset = [cursor - lo[0], -spawn["position"][1], -spawn["position"][2]]
        cursor += hi[0] - lo[0] + GAP
        bounds_lo, bounds_hi = np.minimum(bounds_lo, lo + offset), np.maximum(bounds_hi, hi + offset)
        for key, items in objects.items():
            for o in items:
                if calibrated:
                    o = place(key, o, offset, "")
                else:
                    o.pop("variants", None)
                    move(o, offset)
                out[key].append(o)
        if name == "ttc_n64_fast":
            # N64 TTC imports the Star 4 ("Stomp on the Thwomp") actor as a non-solid
            # enemy sphere, leaving the y=118.2 m alcove unreachable under Galaxy Mario's
            # jump height; replace it with a solid rising Thwomp block matching retail
            # SM64/DS dimensions (3.68 x 4.09 x 2.90 m, 4.0 m vertical rise).
            thwomp = next((e for e in out["enemies"] if e.get("id") == "script_enemy_000" and e.get("kind") == "thwomp"), None)
            if thwomp is not None:
                out["enemies"].remove(thwomp)
                tx, ty, tz = thwomp["position"]
                hx, hy, hz = 1.84, 4.09, 1.45
                verts = [
                    [-hx, 0.0, -hz], [hx, 0.0, -hz], [hx, 0.0, hz], [-hx, 0.0, hz],
                    [-hx, hy, -hz], [hx, hy, -hz], [hx, hy, hz], [-hx, hy, hz],
                ]
                tris = [
                    [0, 1, 2], [0, 2, 3],  # bottom (-y)
                    [4, 6, 5], [4, 7, 6],  # top (+y, rideable)
                    [0, 5, 1], [0, 4, 5],  # -z
                    [2, 7, 3], [2, 6, 7],  # +z
                    [1, 6, 2], [1, 5, 6],  # +x
                    [3, 4, 0], [3, 7, 4],  # -x
                ]
                out["meshes"].append({
                    "id": "ttc_star04_thwomp_block",
                    "position": [float(tx), float(ty + 1.5), float(tz)],
                    "rotation": [0.0, 0.0, 0.0],
                    "vertices": verts,
                    "triangles": tris,
                    "motion": {"kind": "ping_pong", "axis": [0.0, 1.0, 0.0], "amplitude": 2.0, "speed": 1.4, "phase": 0.0},
                })
        if not objects["gravity_fields"]:
            # Flat-gravity sections need an explicit downward box so global retain_direction
            # cannot carry Center of the Universe's tilted planet gravity across stages.
            sec_lo = lo + offset
            sec_hi = hi + offset
            pad = np.array([min(35.0, GAP * 0.45), 120.0, 120.0])
            box_center = ((sec_lo + sec_hi) * 0.5).tolist()
            half_extents = ((sec_hi - sec_lo) * 0.5 + pad).tolist()
            out["gravity_fields"].append({
                "id": f"section_gravity_{name}",
                "kind": "uniform",
                "center": box_center,
                "region_center": box_center,
                "vector": [0.0, -28.0, 0.0],
                "strength": 28.0,
                "priority": 0,
                "radius": 0.01,
                "region_shape": "box",
                "half_extents": half_extents,
                "rotation": [0.0, 0.0, 0.0],
                "inverse": False,
                "falloff": "inverse_square",
                "distance_offset": 0.0,
                "reference_distance": 20.0,
                "distance_mode": "constant",
            })
        starts.append({"position": add(spawn["position"], offset), "yaw": spawn.get("yaw", 0.0), "name": name})
        goal = dict(goal, position=add(goal["position"], offset))
        goal.pop("variants", None)
        goal.pop("requires", None)
        ends.append(goal)
        print(f"{name:14s} offset x {offset[0]:8.1f}  size {np.round(hi - lo)}  meshes {len(objects['meshes'])}")

    for i, (a, b) in enumerate(zip(ends, starts[1:])):
        p0, p1 = np.asarray(a["position"]), np.asarray(b["position"]) + [0, 1.5, 0]
        middle = (p0 + p1) / 2
        middle[1] = max(p0[1], p1[1]) + 60
        length = np.linalg.norm(middle - p0) + np.linalg.norm(p1 - middle)
        out["launchers"].append({"id": f"link_{i + 1}_to_{b['name']}", "position": a["position"], "radius": 2.5,
                                 "path": [p0.tolist(), middle.tolist(), p1.tolist()],
                                 "flight_seconds": round(float(length) / 60, 2), "charge_seconds": 0.5})
        bounds_hi = np.maximum(bounds_hi, middle)
    final = dict(ends[-1], id="supreme_star", kind="star")
    out["collectibles"].append(final)

    spawn = {"position": starts[0]["position"], "yaw": starts[0]["yaw"]}
    output = CALIBRATED if calibrated else OUTPUT
    level = {"schema_version": 1, "id": output.stem, "name": "Supreme challenge (calibrated)" if calibrated else "Supreme challenge (draft)",
             "description": __doc__.split("\n")[0], "physics_profile": "galaxy", "player_physics": physics,
             "spawn": spawn, "bounds": {"min": (bounds_lo - 60).tolist(), "max": (bounds_hi + 60).tolist()},
             "max_steps": 108000, "default_variant": "main",
             "variants": [{"id": "main", "name": "All four", "goal_star": "supreme_star", "spawn": spawn}],
             "gravity": {"mode": "uniform", "vector": [0, -28, 0], "retain_direction": True}, **out}
    if calibrated:  # the networks of the calibrated Center see its dangers and turning platforms
        level.update(observe_hazards=True, observe_dangers=True, observe_turning=True, observe_third_turning=True)
    output.write_text(json.dumps(level), encoding="utf-8")
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / f"runs/supreme_challenge{'_calibrated' * calibrated}_sections.json").write_text(json.dumps({"starts": starts, "ends": ends}))
    print("wrote", output.relative_to(ROOT), f"{output.stat().st_size / 1e6:.1f} MB, {len(out['meshes'])} meshes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibrated", action="store_true", help="write the calibrated course to its own file")
    build(parser.parse_args().calibrated)
