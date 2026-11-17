"""Generic object layer for the static Super Mario 64 course imports.

`add_course_objects(document, source, folder, area)` takes the document of `import_sm64.import_level` and adds what
the decompilation defines in a course-independent way:

* water boxes (`COL_WATER_BOX`) as `water` bodies (ids below 10 are water; the toxic haze and mist boxes of Hazy Maze
  Cave are left out);
* platforms from the generic behaviors, with the collision models and trajectories looked up in the behavior tables:
  `bhvPlatformOnTrack` (carpets, ski lifts, checkered and grate platforms), `bhvOctagonalPlatformRotating`,
  `bhvSlidingPlatform2` (vertical and horizontal), `bhvSeesawPlatform`;
* poles, flamethrowers, recovery hearts, coin formations and the blue-coin switch with its hidden coins;
* simplified enemy markers and 1-up mushrooms from the macro lists.

Course-specific objects (Rainbow Ride's donuts and switch, elevators with per-course heights, Whomp's Fortress
platforms, Bowser machinery, doors, warps, ...) stay in the import report.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64 as static  # noqa: E402
import import_sm64_dynamic as dynamic  # noqa: E402
import import_sm64_rr as rr  # noqa: E402

FPS = rr.FPS
TICKS_TO_RAD = rr.TICKS_TO_RAD
BEHAVIORS = {"bhvPlatformOnTrack", "bhvOctagonalPlatformRotating", "bhvSlidingPlatform2", "bhvSeesawPlatform",
             "bhvPoleGrabbing", "bhvFlamethrower"}
# Macro presets that become simplified enemy markers (the AI is not simulated) and 1-up mushrooms.
GOOMBA_LIKE = {"macro_goomba_triplet_spawner", "macro_huge_goomba", "macro_tiny_goomba", "macro_scuttlebug",
               "macro_spindrift", "macro_snufit", "macro_mr_i", "macro_swoop_1", "macro_swoop_2", "macro_fly_guy", "macro_koopa_shell_underwater",
               "macro_monty_mole", "macro_pokey", "macro_chuckya", "macro_penguin_tuxie", "macro_enemy_lakitu", "macro_bully", "macro_big_bully",
               "macro_mad_piano", "macro_fire_spitter", "macro_circling_amp", "macro_homing_amp", "macro_piranha_plant"}
BOBOMB_LIKE = set()  # Bob-ombs and Goombas are already markers in the static import
ONE_UPS = {"macro_1up", "macro_1up_jump_on_approach", "macro_hidden_1up", "macro_1up_walking", "macro_hidden_1up_in_pole"}
WATER_ID_LIMIT = 10


def symbol_index(source):
    """`Collision` array name -> file, over every level object folder and actor."""
    result = {}
    for path in list(source.glob("levels/*/*/collision.inc.c")) + list(source.glob("actors/*/collision.inc.c")):
        for match in re.finditer(r"const\s+Collision\s+(\w+)\s*\[\s*\]", path.read_text(encoding="utf-8-sig")):
            result[match[1]] = path
    return result


def trajectory_index(source):
    result = {}
    for path in list(source.glob("levels/*/areas/*/trajectory.inc.c")) + list(source.glob("levels/*/trajectory.inc.c")):
        text = path.read_text(encoding="utf-8-sig")
        for match in re.finditer(r"const\s+Trajectory\s+(\w+)\s*\[\s*\]\s*=\s*\{(.*?)\};", text, re.S):
            points = re.findall(r"TRAJECTORY_POS\(\s*\d+\s*,\s*/\*pos\*/\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", match[2])
            if points:
                result[match[1]] = [[int(v) for v in p] for p in points]
    return result


def behavior_table(source, behavior_file, name):
    """The identifiers of a `static ... name[] = { a, b, NULL }` table (None for NULL)."""
    text = (source / "src/game/behaviors" / behavior_file).read_text(encoding="utf-8-sig")
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    match = re.search(rf"{name}\s*\[\s*\]\s*=\s*\{{(.*?)\}};", text, re.S)
    if not match:
        raise static.ImportFailure(f"{name} not found in {behavior_file}")
    return [None if item.strip() == "NULL" else item.strip() for item in match[1].split(",") if item.strip()]


def water_boxes(collision_text, scale, floor_y):
    """`COL_WATER_BOX(id, x1, z1, x2, z2, y)` -> (water bodies, skipped boxes)."""
    constants = static.IntegerConstants(collision_text)
    water, skipped = [], []
    for call in static.calls(collision_text):
        if call.name != "COL_WATER_BOX" or len(call.args) != 6:
            continue
        identifier, x1, z1, x2, z2, y = (constants.value(a) for a in call.args)
        if identifier >= WATER_ID_LIMIT:
            skipped.append({"line": call.line, "id": identifier, "reason": "Not a water box (toxic haze or mist); not simulated"})
            continue
        top = y * scale
        x1, x2, z1, z2 = x1 * scale, x2 * scale, z1 * scale, z2 * scale
        water.append({"id": f"water_{len(water):02d}_line_{call.line}", "vertices": [[x1, top, z1], [x2, top, z1], [x2, top, z2], [x1, top, z2]],
                      "triangles": [[0, 1, 2], [0, 2, 3]], "depth": float(min(max(top - floor_y, 2.0), 250.0)),
                      "source": {"collision_line": call.line, "water_id": identifier, "surface_units": y,
                                 "notice": "The box has no bottom in the game; the depth is capped at the lowest collision vertex (at most 250 m)."}})
    return water, skipped


def add_course_objects(document, source, folder, area=1, scale=0.01, version="us"):
    source = Path(source).resolve()
    level = source / "levels" / folder
    collision_path = level / "areas" / str(area) / "collision.inc.c"
    report = document["metadata"]["import_report"]
    unsupported = report["unsupported_records"]
    mapped = report["mapped_objects"]
    handled = []
    stats = {"water": 0, "platforms": 0, "poles": 0, "flames": 0, "hearts": 0, "enemies": 0, "one_ups": 0, "formation_coins": 0}

    # water ---------------------------------------------------------------------------------------------
    text = static.resolve_conditionals(collision_path.read_text(encoding="utf-8-sig"), version)
    floor_y = min(v[1] for mesh in document["meshes"] for v in mesh["vertices"])
    water, skipped = water_boxes(text, scale, floor_y)
    if water:
        document["water"] = water
        stats["water"] = len(water)
    water_lines = {item["source"]["collision_line"] for item in water}
    skipped_lines = {item["line"] for item in skipped}
    unsupported[:] = [e for e in unsupported if not (e.get("macro") == "COL_WATER_BOX" and e.get("line") in water_lines)]
    for item in skipped:
        unsupported.append({"source": "collision", "macro": "COL_WATER_BOX", **item})

    # objects ------------------------------------------------------------------------------------------
    symbols, trajectories = symbol_index(source), trajectory_index(source)
    cache, meshes, poles, hazards, hearts, collectibles, enemies = {}, [], [], [], [], [], []
    files = document["provenance"]["files"]
    known = {f["path"] for f in files}

    def remember(path):
        info = static.file_info(Path(path), source)
        if info["path"] not in known:
            known.add(info["path"])
            files.append(info)
        return info["path"]

    def template(symbol):
        if symbol not in cache:
            path = symbols.get(symbol)
            if path is None:
                raise static.ImportFailure(f"No collision file defines {symbol}")
            parsed, _ = static.parse_collision(static.resolve_conditionals(path.read_text(encoding="utf-8-sig"), version), scale)
            cache[symbol] = (parsed, remember(path))
        return cache[symbol]

    def add_mesh(identifier, symbol, position, yaw, source_info, **extra):
        parsed, label = template(symbol)
        for index, part in enumerate(parsed):
            meshes.append({"id": identifier if len(parsed) == 1 else f"{identifier}_{index}", "vertices": part["vertices"], "triangles": part["triangles"],
                           "surfaces": list(part["surfaces"]), "position": list(position), "rotation": [0.0, yaw, 0.0],
                           "source": {**source_info, "collision_file": label}, **extra})

    script_text = (level / "script.c").read_text(encoding="utf-8-sig")
    constants = static.IntegerConstants(script_text)
    objects, _, _ = static.select_script_objects(script_text, folder, area)
    for call in objects:
        if call.name not in ("OBJECT", "OBJECT_WITH_ACTS") or len(call.args) < 9:
            continue
        behavior = call.args[8].strip().lstrip("&")
        if behavior not in BEHAVIORS:
            continue
        units = [constants.value(v) for v in call.args[1:4]]
        position = [v * scale for v in units]
        yaw = math.radians(constants.value(call.args[5]))
        parameter = rr.bparam(call.args[7], constants)
        flags, second = (parameter >> 16) & 0xFFFF, (parameter >> 16) & 0xFF
        identifier = f"{folder}_{behavior.removeprefix('bhv').lower()}_{call.line:03d}"
        info = {"script_file": (level / "script.c").relative_to(source).as_posix(), "script_line": call.line, "behavior": behavior,
                "position_units": units, "behavior_parameter": parameter}
        try:
            if behavior == "bhvPlatformOnTrack":
                models = behavior_table(source, "platform_on_track.inc.c", "sPlatformOnTrackCollisionModels")
                paths = behavior_table(source, "platform_on_track.inc.c", "sPlatformOnTrackPaths")
                symbol, trajectory = models[(flags & 0x70) >> 4], trajectories.get(paths[flags & 0xF])
                if trajectory is None:
                    raise static.ImportFailure(f"Trajectory {paths[flags & 0xF]} not found")
                path = [[v * scale for v in point] for point in trajectory]
                motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0, "phase": 0.0, "path": path,
                          "path_speed": rr.TRACK_SPEED * FPS * scale, "path_once": True, "trigger_delay": rr.CARPET_WAIT_FRAMES / FPS}
                if flags & 0x100:  # PLATFORM_ON_TRACK_BP_RETURN_TO_START: it goes back to the start by itself
                    motion["reset_seconds"] = 0.5
                else:
                    motion.update(fall_gravity=rr.CARPET_GRAVITY, reset_seconds=rr.CARPET_RESET_FRAMES / FPS)
                add_mesh(identifier, symbol, path[0], yaw, {**info, "trajectory": paths[flags & 0xF]}, motion=motion)
                note = "Original collision and trajectory; starts after Mario stands on it for 21 frames at 10 units/frame (a ski lift's acceleration, pauses and rocking are not modelled)."
            elif behavior == "bhvOctagonalPlatformRotating":
                symbol = behavior_table(source, "rotating_octagonal_plat.inc.c", "sOctagonalPlatformCollision")[second]
                ticks = [300, -300, 600, -600][(parameter >> 24) & 0xFF]
                add_mesh(identifier, symbol, position, yaw, {**info, "yaw_ticks_per_frame": ticks},
                         motion={"kind": "rotate", "axis": [0, 1, 0], "speed": ticks * TICKS_TO_RAD * FPS, "phase": 0.0})
                note = "Original collision and constant yaw rate."
            elif behavior == "bhvSlidingPlatform2":
                index = (flags & 0x0380) >> 7
                symbol = behavior_table(source, "sliding_platform_2.inc.c", "sSlidingPlatform2CollisionData")[index]
                if symbol is None:
                    raise static.ImportFailure("Sliding platform without collision data")
                length = 50 * (flags & 0x3F)
                reverse = bool(flags & 0x40)
                if index in (5, 6):  # vertical: Y = home + distance * direction, distance in [-length, 0]
                    delta = [0.0, (length if reverse else -length) * scale, 0.0]
                else:  # horizontal along the yaw (turned around by 0x40), distance in [-length, 0]
                    heading = yaw + (math.pi if reverse else 0.0)
                    delta = [-math.sin(heading) * length * scale, 0.0, -math.cos(heading) * length * scale]
                end = [position[i] + delta[i] for i in range(3)]
                pause = rr.STOP_FRAMES / FPS
                speed = (10.0 if index in (5, 6) else 15.0) * FPS * scale
                add_mesh(identifier, symbol, position, yaw, {**info, "travel_units": length},
                         motion={"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0, "amplitude": 0.0, "path": [position, end], "path_speed": speed,
                                 "path_loop": False, "path_pauses": [{"distance": 0.0, "seconds": pause}, {"distance": length * scale, "seconds": pause}]})
                note = "Original collision, travel length and speed; 11-frame stops at both ends."
            elif behavior == "bhvSeesawPlatform":
                symbol = behavior_table(source, "seesaw_platform.inc.c", "sSeesawPlatformCollisionModels")[second]
                add_mesh(identifier, symbol, position, yaw, info,
                         motion={"kind": "seesaw", "axis": [1, 0, 0], "speed": 0.0, "phase": 0.0, "unit_scale": 1.0 / scale})
                note = "Original collision; tilt from bhv_seesaw_platform_update."
            elif behavior == "bhvPoleGrabbing":
                height = second * 10
                poles.append({"id": f"{folder}_pole_{call.line:03d}", "position": position, "height": height * scale, "radius": 0.8,
                              "source": {**info, "hitbox_height_units": height}})
                note = "Original position and hitbox; climbing follows act_holding_pole."
            else:  # bhvFlamethrower
                hazards.append(rr.flame_hazard(f"{folder}_flamethrower_{call.line:03d}", position, yaw, scale, info))
                note = "Periodic flame_jet hazard with the flamethrower timings."
            mapped.append(static.record(call, note, classification="reference_approximation", entity_id=identifier))
            handled.append(call)
            stats["platforms" if behavior not in ("bhvPoleGrabbing", "bhvFlamethrower") else "poles" if behavior == "bhvPoleGrabbing" else "flames"] += 1
        except (static.ImportFailure, IndexError, KeyError) as exc:
            unsupported.append(static.record(call, f"Generic behavior could not be imported: {exc}", behavior=behavior))
            handled.append(call)  # replaces the older record below
            unsupported[:] = [e for e in unsupported if not (e.get("line") == call.line and e.get("reason", "").startswith("Unsupported behavior"))]

    # macro objects ---------------------------------------------------------------------------------------
    macro_path = level / "areas" / str(area) / "macro.inc.c"
    floor_meshes = list(document["meshes"])
    formation_calls, blue_switches, blue_coins = [], [], []
    if macro_path.is_file():
        macro_text = macro_path.read_text(encoding="utf-8-sig")
        macro_constants = static.IntegerConstants(macro_text)
        for number, call in enumerate(static.calls(macro_text)):
            if not call.name.startswith("MACRO_OBJECT") or call.name == "MACRO_OBJECT_END" or not call.args:
                continue
            preset = call.args[0]
            units = [macro_constants.value(v) for v in call.args[2:5]] if len(call.args) >= 5 else None
            if preset in rr.FORMATION_PRESETS:
                coins = rr.formation_coins(call, number, scale, macro_constants, floor_meshes)
                collectibles.extend(coins)
                stats["formation_coins"] += len(coins)
            elif preset == "macro_recovery_heart" and units:
                hearts.append({"id": f"{folder}_heart_{number:03d}", "position": [units[0] * scale, units[1] * scale + .25, units[2] * scale], "radius": 0.5,
                               "source": {"preset": preset, "macro_line": call.line, "position_units": units}})
                stats["hearts"] += 1
            elif preset == "macro_blue_coin_switch":
                blue_switches.append(dynamic.switch_entity(call, number, scale, macro_constants))
            elif preset == "macro_hidden_blue_coin":
                blue_coins.append(dynamic.coin_adapters(call, number, scale, macro_constants, floor_meshes)[0])
            elif preset in GOOMBA_LIKE | BOBOMB_LIKE and units:
                kind = "bobomb" if preset in BOBOMB_LIKE else "goomba"
                enemies.append({"id": f"{folder}_enemy_{number:03d}", "kind": kind, "position": [units[0] * scale, units[1] * scale + .55, units[2] * scale],
                                "radius": .55, "patrol": [], "speed": 0, "health": 1,
                                "source": {"preset": preset, "macro_line": call.line, "classification": "simplified_marker",
                                           "notice": "A stationary stompable marker; the original behavior and AI are not simulated."}})
                stats["enemies"] += 1
            elif preset in ONE_UPS and units:
                collectibles.append({"id": f"{folder}_one_up_{number:03d}", "kind": "one_up", "position": [units[0] * scale, units[1] * scale + .3, units[2] * scale],
                                     "radius": .4, "value": 1, "source": {"preset": preset, "macro_line": call.line, "position_units": units}})
                stats["one_ups"] += 1
            else:
                continue
            formation_calls.append(call)
        for coin in collectibles:
            coin["id"] = coin["id"].replace("ttc_", f"{folder}_")
        for entity in blue_switches:
            entity["id"] = entity["id"].replace("ttc_", f"{folder}_")
        for coin in blue_coins:
            coin["id"] = coin["id"].replace("ttc_", f"{folder}_")
        if blue_switches:
            for coin in blue_coins:
                nearest = min(blue_switches, key=lambda s: sum((a - b) ** 2 for a, b in zip(s["position"], coin["position"])))
                coin["spawn"] = {"trigger": "switch", "source": nearest["id"], "at": "authored", "lifetime_steps": dynamic.BLUE_COIN_LIFETIME_STEPS}
            document["switches"] = list(document.get("switches") or []) + blue_switches
        else:
            for coin in blue_coins:
                coin["kind"] = "coin"
        collectibles.extend(blue_coins)

    for call in formation_calls:
        mapped.append(static.record(call, "Original macro placement mapped to a simplified entity (see the entity's source notice).", classification="reference_approximation"))
    handled_lines = {c.line for c in handled + formation_calls}
    handled_macros = {c.name for c in handled + formation_calls}
    unsupported[:] = [e for e in unsupported if not (e.get("line") in handled_lines and e.get("macro") in handled_macros and "Generic behavior could not" not in e.get("reason", ""))]
    document["meshes"].extend(meshes)
    document["collectibles"].extend(collectibles)
    for key, items in (("poles", poles), ("hearts", hearts), ("enemies", enemies)):
        if items:
            document[key] = list(document.get(key) or []) + items
    if hazards:
        document["hazards"] = list(document.get("hazards") or []) + hazards
    stats["platforms"] = len(meshes)
    report["generic_objects"] = stats
    document["metadata"]["original_dynamic_geometry"] = bool(meshes)
    return stats
