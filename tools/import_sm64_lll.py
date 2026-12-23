"""Import the inside of Lethal Lava Land's volcano (area 2) for acts 5 and 6.

The collision, stars, coins, poles and hearts come from the course importers; this module adds what the
two stars are reached with, read from the decompiled behaviors:

* the checkerboard platforms (`bhvPlatformOnTrack`): doubled in height as drawn, they start 21 frames
  after Mario stands on them, run their trajectory at 10 units/frame while turning across it and rolling
  with its slope, fall at its end and start over when left alone;
* the falling wall (`bhvLLLVolcanoFallingTrap`), which falls into a bridge as Mario comes near;
* the rotating block with fire bars (`bhvLLLRotatingBlockWithFireBars`), awake near Mario;
* the flamethrowers, with the shorter and slower flames of their second byte;
* the lava, which throws Mario up and burns him (`player_physics.n64_lava_boost`).

Mario starts where the level's warp into the volcano drops him.

    python tools/import_sm64_lll.py --source local_assets/sm64_source --output levels/sm64_lll_volcano_original.json --force
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64 as static  # noqa: E402
import import_sm64_objects as objects  # noqa: E402
import import_sm64_rr as rr  # noqa: E402
from sm64_responses import add_game_body, add_source_player  # noqa: E402

AREA = 2
FPS = rr.FPS
TICKS_TO_RAD = rr.TICKS_TO_RAD
WARP_BEHAVIOR = "bhvAirborneWarp"
CENTER_OFFSET = 0.55
# `fire_bar_act_2`, `fire_bar_spawn_flames` and `bhvLLLRotatingHexFlame`.
BLOCK_TICKS = -0x100
BLOCK_WAKE, BLOCK_SLEEP = 3000, 3200
BALLS, BALL_START, BALL_STEP, BALL_LIFT, BALL_RADIUS = 4, 200, 150, 100, 50
# `bhv_flamethrower_loop` with second byte 2: slower flames over the same lifetime.
SLOW_FLAME_RANGE_UNITS = 50 * 15
TRAP_RADIUS_UNITS = 1000
# `platform_on_track_act_wait_for_mario`, `..._mario_not_on_platform` (150 frames, 40 blinks).
CHECKERED_TYPE = 2
HANDLED = ("bhvPlatformOnTrack", "bhvLLLVolcanoFallingTrap", "bhvLLLRotatingBlockWithFireBars", "bhvFlamethrower")
STARS = {"script_collectible_000": ("star_05", "Hot-Foot-It into the Volcano"),
         "script_collectible_001": ("star_06", "Elevator Tour in the Volcano")}


def script_objects(source):
    path = Path(source) / "levels" / "lll" / "script.c"
    text = path.read_text(encoding="utf-8-sig")
    constants = static.IntegerConstants(text)
    selected, _, _ = static.select_script_objects(text, "lll", AREA)
    result = []
    for call in selected:
        if call.name not in ("OBJECT", "OBJECT_WITH_ACTS"):
            continue
        result.append({"call": call, "behavior": call.args[8].strip().lstrip("&"),
                       "units": [constants.value(v) for v in call.args[1:4]], "yaw_degrees": constants.value(call.args[5]),
                       "parameter": call.args[7], "constants": constants})
    return result


def import_lll_volcano(source, scale=0.01, version="us", enemies=False):
    source = Path(source).resolve()
    level = source / "levels" / "lll"
    found = script_objects(source)
    warp = next(item for item in found if item["behavior"] == WARP_BEHAVIOR)
    spawn = [warp["units"][0] * scale, warp["units"][1] * scale + CENTER_OFFSET, warp["units"][2] * scale]
    collision = level / "areas" / str(AREA) / "collision.inc.c"
    document = static.import_level(collision=collision, source=source, level="lll", area=AREA, scale=scale, script=level / "script.c",
                                   macro=level / "areas" / str(AREA) / "macro.inc.c", version=version, spawn=spawn)
    objects.add_course_objects(document, source, "lll", AREA, scale, version)
    document["spawn"]["yaw"] = math.radians(warp["yaw_degrees"])
    document["metadata"]["spawn_source"] = "area_2_airborne_warp_plus_0.55m_center_offset"
    report = document["metadata"]["import_report"]
    files = document["provenance"]["files"]
    known = {f["path"] for f in files}

    def remember(path):
        info = static.file_info(Path(path), source)
        if info["path"] not in known:
            known.add(info["path"])
            files.append(info)
        return info["path"]

    symbols = objects.symbol_index(source)
    trajectories = objects.trajectory_index(source)

    def parts(symbol):
        path = symbols.get(symbol)
        if path is None:
            raise static.ImportFailure(f"No collision file defines {symbol}")
        parsed, _ = static.parse_collision(static.resolve_conditionals(path.read_text(encoding="utf-8-sig"), version), scale)
        return parsed, remember(path)

    def add_mesh(identifier, symbol, position, yaw, info, motion, stretch=1.0):
        parsed, label = parts(symbol)
        for index, part in enumerate(parsed):
            vertices = [[x, y * stretch, z] for x, y, z in part["vertices"]]
            document["meshes"].append({"id": identifier if len(parsed) == 1 else f"{identifier}_{index}", "vertices": vertices,
                                       "triangles": part["triangles"], "surfaces": list(part["surfaces"]), "position": list(position),
                                       "rotation": [0.0, yaw, 0.0], "motion": motion, "source": {**info, "collision_file": label}})

    # The generic importer drives the platforms without their turning; they are rebuilt here.
    document["meshes"] = [m for m in document["meshes"] if m.get("source", {}).get("behavior") != "bhvPlatformOnTrack"]
    hazards = [h for h in document["hazards"] if h.get("source", {}).get("behavior") != "bhvFlamethrower"]
    lines = {item["call"].line for item in found if item["behavior"] in HANDLED}
    for key in ("mapped_objects", "unsupported_records"):
        report[key] = [e for e in report[key] if not (e.get("line") in lines and e.get("macro", "").startswith("OBJECT"))]
    models = objects.behavior_table(source, "platform_on_track.inc.c", "sPlatformOnTrackCollisionModels")
    paths = objects.behavior_table(source, "platform_on_track.inc.c", "sPlatformOnTrackPaths")
    for item in found:
        behavior, units, call = item["behavior"], item["units"], item["call"]
        position = [v * scale for v in units]
        yaw = math.radians(item["yaw_degrees"])
        if behavior not in HANDLED:
            continue
        parameter = rr.bparam(item["parameter"], item["constants"])
        flags, second = (parameter >> 16) & 0xFFFF, (parameter >> 16) & 0xFF
        identifier = f"lll_{behavior.removeprefix('bhv').lower()}_{call.line:03d}"
        info = {"script_file": "levels/lll/script.c", "script_line": call.line, "behavior": behavior,
                "position_units": units, "behavior_parameter": parameter}
        if behavior == "bhvPlatformOnTrack":
            kind = (flags & 0x70) >> 4
            if kind != CHECKERED_TYPE or flags & 0x300:
                raise static.ImportFailure("Only falling checkerboard platforms are expected in the volcano")
            path = [[v * scale for v in point] for point in trajectories[paths[flags & 0xF]]]
            motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0, "path": path, "path_speed": rr.TRACK_SPEED * FPS * scale,
                      "path_once": True, "trigger_delay": rr.CARPET_WAIT_FRAMES / FPS, "fall_gravity": rr.CARPET_GRAVITY,
                      "reset_seconds": rr.CARPET_RESET_FRAMES / FPS,
                      # `DONT_TURN_YAW` clear turns it; `DONT_TURN_ROLL` set rolls it, despite the name.
                      "sm64": {"actor": "track", "yaw": yaw, "turn": not flags & 0x400, "tilt": bool(flags & 0x800)}}
            add_mesh(identifier, models[kind], path[0], 0.0, {**info, "trajectory": paths[flags & 0xF]}, motion, stretch=2.0)
            note = "Original collision and trajectory, with the platform's waiting, turning, rolling, falling and return."
        elif behavior == "bhvLLLVolcanoFallingTrap":
            motion = {"kind": "rotate", "axis": [1, 0, 0], "speed": 0.0,
                      "sm64": {"actor": "falling_wall", "radius": TRAP_RADIUS_UNITS * scale}}
            add_mesh(identifier, "lll_seg7_collision_falling_wall", position, yaw, info, motion)
            note = "Original collision with the source's fall, rest and rise."
        elif behavior == "bhvLLLRotatingBlockWithFireBars":
            rate = BLOCK_TICKS * TICKS_TO_RAD
            near = [BLOCK_WAKE * scale, BLOCK_SLEEP * scale]
            motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0,
                      "sm64": {"actor": "near_spin", "rate": rate, "start": near[0], "stop": near[1]}}
            add_mesh(identifier, "lll_seg7_collision_rotating_fire_bars", position, yaw, info, motion)
            hazards.append({"id": f"{identifier}_flames", "kind": "fire_bar", "position": position, "size": [1.0, 1.0, 1.0],
                            "rotation": [0.0, yaw, 0.0],
                            "fire_bar": {"balls": BALLS, "sticks": 2, "angular_speed": rate * FPS, "stick_distance": BALL_START * scale,
                                         "ball_spacing": BALL_STEP * scale, "lift": BALL_LIFT * scale, "sensor_radius": BALL_RADIUS * scale,
                                         "near": near},
                            "source": {**info, "classification": "reference_approximation"}})
            note = "Original block collision and turn rate; its flames are two rows of four that hurt without setting Mario alight."
        elif behavior == "bhvFlamethrower":
            hazard = rr.flame_hazard(identifier, position, yaw, scale, info)
            if second == 2:
                hazard["flame_jet"]["range"] = SLOW_FLAME_RANGE_UNITS * scale
            hazards.append(hazard)
            note = "Periodic flame_jet hazard with the flamethrower timings; flames hurt without setting Mario alight."
        report["mapped_objects"].append(static.record(call, note, classification="reference_approximation", entity_id=identifier))
    document["hazards"] = hazards
    if enemies:
        macro_path = level / "areas" / str(AREA) / "macro.inc.c"
        macro_text = static.resolve_conditionals(macro_path.read_text(encoding="utf-8-sig"), version)
        macro_calls = static.calls(macro_text)
        macro_lines = set()
        enemy_list = list(document.get("enemies", []))
        for call in macro_calls:
            if call.name not in ("MACRO_OBJECT", "MACRO_OBJECT_WITH_BEH_PARAM"):
                continue
            preset = call.args[0].strip()
            if preset not in ("macro_small_bully", "macro_bouncing_fireball_2"):
                continue
            yaw_deg = int(call.args[1].strip())
            units = [int(v.strip()) for v in call.args[2:5]]
            pos = [v * scale for v in units]
            yaw_rad = math.radians(yaw_deg)
            macro_lines.add(call.line)
            if preset == "macro_small_bully":
                eid = f"lll_small_bully_{call.line:03d}"
                enemy_list.append({
                    "id": eid,
                    "kind": "sm64_bully",
                    "position": pos,
                    "radius": 73.0 * scale,
                    "sm64_bully": {"yaw": yaw_rad, "unit_scale": scale},
                })
                note = "Optional bhvSmallBully actor (patrol/chase/back-up/knockback/lava-death from bully.inc.c; coin drop omitted)."
            else:
                eid = f"lll_bouncing_fireball_{call.line:03d}"
                enemy_list.append({
                    "id": eid,
                    "kind": "sm64_bouncing_fireball",
                    "position": pos,
                    "radius": 50.0 * scale,
                    "sm64_bouncing_fireball": {"yaw": yaw_rad, "unit_scale": scale},
                })
                note = "Optional bhvBouncingFireball spawner and tangible bouncing flame (bouncing_fireball.inc.c; reference flame damage)."
            report["mapped_objects"].append(
                static.record(call, note, classification="reference_approximation", entity_id=eid)
            )
        document["enemies"] = enemy_list
        report["unsupported_records"] = [
            e for e in report["unsupported_records"]
            if not (e.get("macro", "").startswith("MACRO_OBJECT") and e.get("line") in macro_lines)
        ]
    report["moving_meshes"] = sum(1 for m in document["meshes"] if m.get("motion"))
    del report["generic_objects"]

    add_source_player(document, source, scale)
    document["player_physics"]["n64_lava_boost"] = True
    variants = [{"id": "static", "name": "Static collision inspection", "time_scale": 1}]
    for collectible, (identifier, name) in STARS.items():
        variants.append({"id": identifier, "name": name, "time_scale": 1, "goal_star": collectible})
    document["variants"], document["default_variant"] = variants, "star_05"
    document["max_steps"] = 5400
    document["id"] = "sm64_lll_volcano_original"
    document["name"] = "Lethal Lava Land: inside the volcano"
    document["description"] = ("The volcano of Lethal Lava Land with the platforms, falling wall, fire bars, flamethrowers, poles and "
                               "lava of acts 5 and 6. Bullies, bouncing fireballs and burning are not simulated.")
    document["provenance"].update(kind="local_decomp_dynamic_geometry", fidelity="original_collision_reference_motion",
                                  notice="Original locally read static and object collision plus placements; reference actors read from the "
                                         "decompiled behaviors. Mario's movement is the framework's mario64 profile with the source's lava.",
                                  original_collision_data=True, original_movement_physics=False, exact_original_runtime=False)
    commit = rr.source_commit(source)
    if commit:
        document["provenance"]["source_commit"] = commit
    document["metadata"].update(original_dynamic_geometry=True, original_movement_physics=False, original_enemy_behaviors=False)
    document["metadata"]["limitations"] = [
        *([] if enemies else ["The two small bullies and the two bouncing fireballs of the volcano are omitted."]),
        *(["The optional small bullies and bouncing fireballs use source timings/constants with reference knockback/flame damage and omit bully coin drops."] if enemies else []),
        "Flames take health and push without setting Mario alight (no ACT_BURNING_* states).",
        "Very slippery floors use the framework's reduced grip, not the source's sliding states.",
        "The warp from the outside, the sound loop and the haze above the lava are omitted.",
    ]
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Local n64decomp/sm64 checkout")
    parser.add_argument("--output", type=Path, default=Path("levels/sm64_lll_volcano_original.json"))
    parser.add_argument("--version", choices=sorted(static.VERSIONS), default="us")
    parser.add_argument("--enemies", action="store_true", help="Include the two small bullies and two bouncing fireballs")
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player as the game does (player_physics.n64_body) instead of with the approximations")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        document = import_lll_volcano(args.source, version=args.version, enemies=args.enemies)
        if args.game_body:
            add_game_body(document)
        static.write_atomic(args.output, document, force=args.force)
        report = document["metadata"]["import_report"]
        print(f"Wrote {args.output}: {len(document['meshes'])} meshes ({report['moving_meshes']} moving), "
              f"{len(document['collectibles'])} collectibles, {len(report['unsupported_records'])} unsupported records.")
    except (static.ImportFailure, OSError, ValueError, KeyError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
