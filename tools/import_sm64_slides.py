"""Import the three Super Mario 64 slide courses from a local n64decomp/sm64 checkout.

    Cool, Cool Mountain slide   levels/ccm area 2
    Princess's Secret Slide     levels/pss area 1
    Tall Tall Mountain slide    levels/ttm areas 2 + 3 + 4, stitched through the game's instant warps

Each becomes a level with `terrain: "slide"` (the game's TERRAIN_SLIDE: every floor is slippery),
the original static collision, the coins of the area, a spawn at the area's airborne warp and a
finish star at the end of the slide (door warp, timer-end surface or exit podium). Reward: coins
(+0.1 each), approach to the finish, and the star at the finish (+10, +25 on success).

    python tools/import_sm64_slides.py --source local_assets/sm64_source --output-dir levels --force
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64 as base  # noqa: E402
from sm64_responses import add_game_body, add_source_player  # noqa: E402

SCALE = 0.01
COIN_PRESETS = {"macro_yellow_coin_1", "macro_yellow_coin_2"}
COIN_LINE = "macro_coin_line_horizontal"  # five coins, 160 units apart along the yaw (coin.inc.c)
FINISH_RADIUS = 2.0
SLIDES = [
    {"id": "ccm_slide", "name": "Cool, Cool Mountain — slide", "level": "ccm", "areas": [2],
     "finish": {"special": "special_wooden_door_warp"}, "max_steps": 2400},
    {"id": "princess_secret_slide", "name": "Princess's Secret Slide", "level": "pss", "areas": [1],
     "finish": {"surface": "SURFACE_TIMER_END"}, "max_steps": 2400},
    # Instant-warp displacements (INSTANT_WARP in levels/ttm/script.c): position in the next area = position + displacement.
    {"id": "ttm_slide", "name": "Tall Tall Mountain — slide", "level": "ttm", "areas": [2, 3, 4],
     "displacements": {3: (10240, 7168, 10240), 4: (-11264, 13312, 3072)},
     "finish": {"object": "bhvExitPodiumWarp"}, "max_steps": 3000},
]


def area_offsets(spec):
    """Offset (game units) that expresses every area of the slide in the first area's frame."""
    offsets, total = {}, [0, 0, 0]
    for index, area in enumerate(spec["areas"]):
        if index:
            displacement = spec["displacements"][area]
            total = [total[i] - displacement[i] for i in range(3)]
        offsets[area] = list(total)
    return offsets


def floor_below(meshes, point, reach=3.0):
    """Highest triangle height under `point` (within `reach` meters), or None."""
    x, y, z = point
    best = None
    for mesh in meshes:
        v = mesh["vertices"]
        for a, b, c in mesh["triangles"]:
            p, q, r = v[a], v[b], v[c]
            d = (q[2] - r[2]) * (p[0] - r[0]) + (r[0] - q[0]) * (p[2] - r[2])
            if abs(d) < 1e-12:
                continue
            l1 = ((q[2] - r[2]) * (x - r[0]) + (r[0] - q[0]) * (z - r[2])) / d
            l2 = ((r[2] - p[2]) * (x - r[0]) + (p[0] - r[0]) * (z - r[2])) / d
            l3 = 1 - l1 - l2
            if min(l1, l2, l3) < -1e-6:
                continue
            h = l1 * p[1] + l2 * q[1] + l3 * r[1]
            if y - reach <= h <= y + 0.5 and (best is None or h > best):
                best = h
    return best


def shifted(position, offset):
    return [(position[i] + offset[i]) * SCALE for i in range(3)]


def macro_coins(text, constants, offset, meshes, start_index, unsupported):
    coins, skipped = [], {}
    for call in base.calls(text):
        if not call.name.startswith("MACRO_OBJECT") or call.name == "MACRO_OBJECT_END":
            continue
        preset = call.args[0].strip()
        units = [constants.value(a) for a in call.args[2:5]]
        yaw = math.radians(constants.value(call.args[1]))
        if preset in COIN_PRESETS:
            points = [(units, None)]
        elif preset == COIN_LINE:
            points = [([units[0] + math.sin(yaw) * 160 * (i - 2), units[1], units[2] + math.cos(yaw) * 160 * (i - 2)], i) for i in range(5)]
        else:
            skipped[preset] = skipped.get(preset, 0) + 1
            continue
        for position, index in points:
            point = shifted(position, offset)
            if index is not None:
                floor = floor_below(meshes, point)
                if floor is not None:
                    point[1] = floor
            coins.append({"id": f"slide_coin_{start_index + len(coins):03d}", "kind": "coin", "position": point, "radius": 0.34, "value": 1,
                          "source": {"preset": preset, "macro_line": call.line, "position_units": position}})
    for preset, count in sorted(skipped.items()):
        unsupported.append({"reason": f"{preset} is not imported (not a coin)", "count": count})
    return coins


def find_finish(spec, collision_texts, script_text, level, meshes, offsets):
    finish = spec["finish"]
    if "special" in finish:
        for area, text in collision_texts.items():
            constants = base.IntegerConstants(text)
            for call in base.calls(text):
                if call.name.startswith("SPECIAL_OBJECT") and call.args[0].strip() == finish["special"]:
                    return shifted([constants.value(a) for a in call.args[1:4]], offsets[area]), f"{finish['special']} (area {area})"
    if "surface" in finish:
        points = []
        for mesh in meshes:
            for tri, surface in zip(mesh["triangles"], mesh["surfaces"]):
                if surface == finish["surface"]:
                    points.extend(mesh["vertices"][i] for i in tri)
        if points:
            return [sum(p[i] for p in points) / len(points) for i in range(3)], finish["surface"]
    if "object" in finish:
        constants = base.IntegerConstants(script_text)
        for area in spec["areas"]:
            objects, _, _ = base.select_script_objects(script_text, level, area)
            for call in objects:
                if call.args[8 if call.name == "OBJECT_WITH_ACTS" else 8].strip().lstrip("&") == finish["object"]:
                    return shifted([constants.value(a) for a in call.args[1:4]], offsets[area]), f"{finish['object']} (area {area})"
    raise base.ImportFailure(f"{spec['id']}: could not locate the finish ({finish})")


def build_slide(spec, source):
    source = Path(source)
    folder = source / "levels" / spec["level"]
    script_path = folder / "script.c"
    script_text = script_path.read_text(encoding="utf-8-sig")
    offsets = area_offsets(spec)
    files = [base.file_info(script_path, source)]
    meshes, collectibles, unsupported, mapped = [], [], [], []
    collision_texts = {}
    for area in spec["areas"]:
        offset = offsets[area]
        collision_path = folder / "areas" / str(area) / "collision.inc.c"
        text = collision_path.read_text(encoding="utf-8-sig")
        collision_texts[area] = text
        files.append(base.file_info(collision_path, source))
        area_meshes, report = base.parse_collision(text, SCALE)
        unsupported.extend({"source": f"area {area} collision", **r} for r in report)
        for n, mesh in enumerate(area_meshes):
            mesh["vertices"] = [[(v[i] / SCALE + offset[i]) * SCALE for i in range(3)] for v in mesh["vertices"]]
            mesh["id"] = f"{spec['id']}_area{area}_{n}"
            mesh["source"] = {"file": collision_path.relative_to(source).as_posix(), "area": area, "offset_units": offset}
            meshes.append(mesh)
        # script objects of this area (coins and the like), shifted into the common frame
        objects, _, notes = base.select_script_objects(script_text, spec["level"], area)
        unsupported.extend({"source": "script", **r} for r in notes)
        constants = base.IntegerConstants(script_text)
        found, enemies = [], []
        for call in objects:
            base.convert_object(call, SCALE, constants, found, enemies, unsupported, mapped)
        for item in found:
            if item["kind"] == "coin":
                item["position"] = [item["position"][i] + offset[i] * SCALE for i in range(3)]
                item["id"] = f"slide_coin_{len(collectibles):03d}"
                collectibles.append(item)
        macro_path = folder / "areas" / str(area) / "macro.inc.c"
        if macro_path.is_file():
            macro_text = macro_path.read_text(encoding="utf-8-sig")
            files.append(base.file_info(macro_path, source))
            collectibles.extend(macro_coins(macro_text, base.IntegerConstants(macro_text), offset, meshes, len(collectibles), unsupported))
    # spawn: the airborne warp of the first area
    first = spec["areas"][0]
    objects, _, _ = base.select_script_objects(script_text, spec["level"], first)
    warp = next(c for c in objects if c.args[8].strip().lstrip("&") == "bhvAirborneWarp")
    constants = base.IntegerConstants(script_text)
    spawn_position = shifted([constants.value(a) for a in warp.args[1:4]], offsets[first])
    spawn_yaw = math.radians(constants.value(warp.args[5]))
    finish_at, finish_source = find_finish(spec, collision_texts, script_text, spec["level"], meshes, offsets)
    finish_position = [finish_at[0], finish_at[1] + 0.9, finish_at[2]]
    collectibles.append({"id": "slide_finish", "kind": "star", "position": finish_position, "radius": FINISH_RADIUS, "value": 1,
                         "source": {"finish": finish_source, "notice": "Finish of the slide, as a star: collecting it ends the episode with success."}})
    points = [p for m in meshes for p in m["vertices"]] + [spawn_position] + [c["position"] for c in collectibles]
    bounds = {"min": [min(p[i] for p in points) - (20 if i == 1 else 10) for i in range(3)],
              "max": [max(p[i] for p in points) + 10 for i in range(3)]}
    coins = sum(1 for c in collectibles if c["kind"] == "coin")
    return {
        "schema_version": 1, "id": f"sm64_{spec['id']}_original", "name": f"{spec['name']} (original collision)",
        "game": "Super Mario 64", "physics_profile": "mario64", "terrain": "slide",
        "description": "Slide course imported from the local decompilation: original static collision and coins, slide terrain, finish star at the end.",
        "spawn": {"position": spawn_position, "yaw": spawn_yaw}, "bounds": bounds, "max_steps": spec["max_steps"],
        "default_variant": "slide", "variants": [{"id": "slide", "name": "Reach the end, collecting coins", "time_scale": 1, "goal_star": "slide_finish"}],
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]}, "gravity_fields": [],
        "platforms": [], "meshes": meshes, "collectibles": collectibles, "enemies": [], "hazards": [],
        "reward": {"idle_steps": 600},
        "goals": [{"id": "slide_goal", "star_id": "slide_finish", "description": "Reach the end of the slide"}],
        "provenance": {"kind": "imported_static_geometry", "fidelity": "static_collision_and_coins_slide_terrain_approximated", "files": files, "scale": SCALE,
                       "rights_notice": "Imported source data retains its original rights. The framework MIT license covers the importer code, not imported game-derived data."},
        "metadata": {"units": "meters", "source_level": spec["level"], "source_areas": spec["areas"], "area_offsets_units": {str(k): v for k, v in offsets.items()},
                     "coins": coins, "spawn_source": "bhvAirborneWarp of the first area",
                     "import_report": {"mapped_objects": mapped, "unsupported_records": unsupported},
                     "limitations": ["Slide terrain is an approximation of TERRAIN_SLIDE: no ground friction, gentle steering, gravity along slopes; not the game's exact slide physics.",
                                     "Only coins are imported from the object lists; 1-ups, boxes, signs and blue coins are not.",
                                     "Stitched areas (Tall Tall Mountain) are joined by the instant-warp displacement; the seam is not otherwise simulated."]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("levels"))
    parser.add_argument("--only", nargs="+", choices=[s["id"] for s in SLIDES])
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player as the game does (player_physics.n64_body) instead of with the approximations")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        for spec in SLIDES:
            if args.only and spec["id"] not in args.only:
                continue
            level = add_source_player(build_slide(spec, args.source), args.source, SCALE)
            if args.game_body:
                add_game_body(level)
            target = args.output_dir / f"sm64_{spec['id']}_original.json"
            base.write_atomic(target, level, args.force)
            print(f"{target}: {len(level['meshes'])} meshes, {level['metadata']['coins']} coins, finish at {[round(v, 1) for v in level['collectibles'][-1]['position']]}")
    except (base.ImportFailure, OSError, StopIteration) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
