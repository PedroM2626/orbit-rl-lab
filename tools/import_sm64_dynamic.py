"""Import original TTC collision meshes with deterministic reference clock motion.

Reads a local SM64 checkout; never executes C, extracts a ROM, or downloads assets.
The collision arrays and macro placements are original source data. Motion adapters
are explicitly approximate and do not execute the original actor state machines.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote, urlparse

try:
    from . import import_sm64 as static
except ImportError:
    import import_sm64 as static

TAU = math.tau
FPS = 30.0
TICKS_TO_RAD = TAU / 65536.0
CLOCKS = ("slow", "fast", "stopped")
STAR_NAMES = ("Roll into the Cage", "The Pit and the Pendulums", "Get a Hand",
              "Stomp on the Thwomp", "Timed Jumps on Moving Bars", "Stop Time for Red Coins")

# These collision-folder / actor associations are documented by
# include/macro_presets.inc.c and src/game/behaviors/ttc_*.inc.c.
SPECS = {
    "macro_ttc_rotating_cube": ("rotating_cube", "ttc_rotating_solid.inc.c", "rotating_solid"),
    "macro_ttc_rotating_prism": ("rotating_prism", "ttc_rotating_solid.inc.c", "rotating_solid"),
    "macro_ttc_pendulum": ("pendulum", "ttc_pendulum.inc.c", "pendulum"),
    "macro_ttc_large_treadmill_1": ("large_treadmill", "ttc_treadmill.inc.c", "treadmill"),
    "macro_ttc_small_treadmill_1": ("small_treadmill", "ttc_treadmill.inc.c", "treadmill"),
    "macro_ttc_large_treadmill_2": ("large_treadmill", "ttc_treadmill.inc.c", "treadmill"),
    "macro_ttc_small_treadmill_2": ("small_treadmill", "ttc_treadmill.inc.c", "treadmill"),
    "macro_ttc_push_block": ("push_block", "ttc_moving_bar.inc.c", "moving_bar"),
    "macro_ttc_rotating_hexagon": ("rotating_hexagon", "ttc_cog.inc.c", "cog"),
    "macro_ttc_rotating_triangle": ("rotating_triangle", "ttc_cog.inc.c", "cog"),
    "macro_ttc_pit_block_1": ("pit_block", "ttc_pit_block.inc.c", "pit_block"),
    "macro_ttc_pit_block_2": ("pit_block_2", "ttc_pit_block.inc.c", "pit_block"),
    "macro_ttc_elevator_platform": ("elevator_platform", "ttc_elevator.inc.c", "elevator"),
    "macro_ttc_clock_hand": ("clock_hand", "ttc_2d_rotator.inc.c", "clock_hand"),
    "macro_ttc_spinner": ("spinner", "ttc_spinner.inc.c", "spinner"),
    "macro_ttc_small_gear": ("small_gear", "ttc_2d_rotator.inc.c", "visual_cog"),
    "macro_ttc_large_gear": ("large_gear", "ttc_2d_rotator.inc.c", "visual_cog"),
}
BLUE_COIN_LIFETIME_STEPS = 240  # 200 + 20 * 2 frames at the original 30 FPS == CONTROL_DT
BOX_PRESETS = {"macro_box_three_coins", "macro_box_ten_coins"}
COIN_PRESETS = {"macro_hidden_blue_coin", "macro_box_three_coins", "macro_box_ten_coins", "macro_coin_line_horizontal"}


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def mul(a, value):
    return [x * value for x in a]


def static_floor_height(meshes, x, z, ceiling):
    """Reference for a formation's original onGround projection on static floors."""
    best = None
    for mesh in meshes:
        if mesh.get("motion") or any(mesh.get("rotation", [0, 0, 0])):
            continue
        offset = mesh.get("position", [0, 0, 0])
        px, pz = x - offset[0], z - offset[2]
        for indices in mesh.get("triangles", []):
            a, b, c = (mesh["vertices"][index] for index in indices)
            normal_y = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])
            if normal_y <= 1e-8:
                continue
            denominator = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
            if abs(denominator) < 1e-10:
                continue
            u = ((b[2] - c[2]) * (px - c[0]) + (c[0] - b[0]) * (pz - c[2])) / denominator
            v = ((c[2] - a[2]) * (px - c[0]) + (a[0] - c[0]) * (pz - c[2])) / denominator
            w = 1 - u - v
            if min(u, v, w) < -1e-6:
                continue
            height = u * a[1] + v * b[1] + w * c[1] + offset[1]
            if height <= ceiling + 1e-6 and (best is None or height > best):
                best = height
    return best


def coin_adapters(call, number, scale, constants, floor_meshes):
    preset = call.args[0]
    position_units = [constants.value(value) for value in call.args[2:5]]
    position = mul(position_units, scale)
    yaw = math.radians(constants.value(call.args[1]))
    source = {"preset": preset, "macro_line": call.line, "position_units": position_units,
              "yaw_degrees": constants.value(call.args[1]), "classification": "reference_approximation"}
    if preset == "macro_coin_line_horizontal":
        output = []
        for index in range(5):
            # coin.inc.c uses 160 * (index - 2), not a guessed +/-300 span.
            distance = 160 * (index - 2) * scale
            point = add(position, [math.sin(yaw) * distance, 0, math.cos(yaw) * distance])
            floor = static_floor_height(floor_meshes, point[0], point[2], point[1] + 300 * scale)
            if floor is not None:
                point[1] = floor
            output.append({"id": f"ttc_coin_formation_{number:03d}_{index}", "kind": "coin", "position": point,
                           "radius": .34, "value": 1, "source": {**source, "formation_index": index,
                           "local_offset_units": [0, 0, 160 * (index - 2)], "ground_projection": "static_collision_reference" if floor is not None else "unresolved_macro_height_reference",
                           "notice": "Original local offsets and yaw; static-only floor projection approximates onGround initialization."}})
        return output
    value = 5 if preset == "macro_hidden_blue_coin" else 3 if preset == "macro_box_three_coins" else 10
    if preset == "macro_hidden_blue_coin":
        notice = ("Dormant until the blue-coin switch is ground-pounded, then collectable for "
                  f"{BLUE_COIN_LIFETIME_STEPS} steps (blue_coin.inc.c: 200 frames + 20 two-frame blinks).")
    else:
        notice = ("One collectable bundle released at the box position when the box is ground-pounded; "
                  "the original spawns individual coins with their own physics, which are not executed.")
    return [{"id": f"ttc_coin_bundle_{number:03d}", "kind": "coin", "position": position,
             "radius": .45, "value": value, "source": {**source, "notice": notice}}]


def box_entity(call, number, scale, constants):
    """Exclamation box (macro_box_*_coins): hitbox radius 40, height 30 in exclamation_box.inc.c."""
    units = [constants.value(value) for value in call.args[2:5]]
    size = [80 * scale, 60 * scale, 80 * scale]
    position = [units[0] * scale, units[1] * scale + size[1] / 2, units[2] * scale]
    return {"id": f"ttc_box_{number:03d}", "kind": "box", "position": position, "size": size,
            "source": {"preset": call.args[0], "macro_line": call.line, "position_units": units,
                       "classification": "reference_behavior",
                       "notice": "Contact volume from the original hitbox; broken by a ground pound (the original also accepts punches and dives, which the framework has no action for). Not solid."}}


def switch_entity(call, number, scale, constants):
    """macro_blue_coin_switch: Mario ground-pounds on it (blue_coin.inc.c)."""
    units = [constants.value(value) for value in call.args[2:5]]
    return {"id": f"ttc_blue_coin_switch_{number:03d}", "kind": "ground_pound",
            "position": [units[0] * scale, units[1] * scale + .4, units[2] * scale], "radius": .45,
            "source": {"preset": call.args[0], "macro_line": call.line, "position_units": units,
                       "classification": "reference_approximation",
                       "notice": "Trigger region on the switch; the original is a solid 1/3-scale model whose collision is not imported. Ticking starts after a 6-frame recede that is not modelled."}}


def motion_reference(preset, clock, position, yaw, parameter, scale):
    """Return pose / motion in the public native schema plus auditable parameters."""
    folder, _, actor = SPECS[preset]
    stopped, fast = clock == "stopped", clock == "fast"
    rotation = [0.0, yaw, 0.0]
    result = {"position": list(position), "rotation": rotation}
    reference = {"classification": "reference_approximation", "clock": clock,
                 "source_actor": actor, "macro_parameter": parameter, "source_fps": FPS}
    roll_axis = [math.sin(yaw), 0.0, math.cos(yaw)]
    pitch_axis = [math.cos(yaw), 0.0, -math.sin(yaw)]

    def rotate(axis, speed):
        if not stopped:
            result["motion"] = {"kind": "rotate", "axis": axis, "speed": speed, "phase": 0.0}

    def rail(end, speed, phase=0.0):
        if not stopped:
            result["motion"] = {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0, "amplitude": 0.0,
                                "path": [list(position), end], "path_speed": speed, "path_loop": False,
                                "path_phase": phase, "path_offset": [0, 0, 0]}

    if actor == "rotating_solid":
        # Source waits, dips, sounds, then approaches a 90/120 degree turn.
        # A constant average rotation is deliberately only a reference adapter.
        rotate(roll_axis, (0.75 if fast else 0.32) if folder == "rotating_cube" else (0.95 if fast else 0.40))
        reference.update(source_turn_sides=4 if folder == "rotating_cube" else 3,
                         source_approach_ticks_per_frame=1200, source_initial_delay_frames=40 if fast else 120,
                         limitation="Continuous average rotation replaces waits, dip and stepped turns.")
    elif actor == "pendulum":
        if stopped:
            rotation[2] = 6371.5557 * TICKS_TO_RAD
        else:
            acceleration = 22.0 if fast else 13.0
            # Match the source's constant-acceleration quarter-travel duration.
            frequency = TAU / (4.0 * math.sqrt(2.0 * 6500.0 / acceleration) / FPS)
            result["motion"] = {"kind": "swing", "axis": roll_axis, "speed": frequency,
                                "amplitude": 6500.0 * TICKS_TO_RAD, "phase": math.pi / 2}
        reference.update(source_initial_angle_ticks=6371.5557 if stopped else 6500.0,
                         source_angle_accel_ticks_per_frame_squared=0 if stopped else 22 if fast else 13,
                         limitation="Harmonic swing approximates the original accelerated pendulum.")
    elif actor == "treadmill":
        speed = 0.0 if stopped else 0.084 * (100 if fast else 50) * FPS * scale
        result["surface_velocity"] = mul(roll_axis, speed)
        reference.update(source_forward_speed_units_per_frame=0.0 if stopped else 8.4 if fast else 4.2,
                         limitation="Constant world-space surface carry; no original master-treadmill/RNG logic.")
    elif actor == "moving_bar":
        reach = mul(roll_axis, 250 * scale)
        if stopped:
            result["position"] = add(position, reach)
        else:
            rail(add(position, reach), 1.3 if fast else 1.0)
        reference.update(source_extended_offset_units=250, source_initial_delay_frames=30 if fast else 55,
                         source_desync_frames=10 * parameter,
                         limitation="Uniform out/back rail replaces pullback, overshoot, acceleration and waits.")
    elif actor == "cog":
        rotate([0, 1, 0], (400 if fast else 200) * TICKS_TO_RAD * FPS)
        reference.update(source_yaw_ticks_per_frame=0 if stopped else 400 if fast else 200,
                         limitation="Normal slow/fast angular rate; original random reversals absent.")
    elif actor == "pit_block":
        rise = 330 * scale
        if stopped:
            result["position"][1] += rise
        else:
            up, down, wait = (18, 11, 30) if fast else (11, 9, 50)
            # Preserve the average round-trip period, including the two waits.
            speed = (2 * rise) / ((330 / up + 330 / down + wait) / FPS)
            rail(add(position, [0, rise, 0]), speed)
        reference.update(source_peak_offset_units=330,
                         limitation="Symmetric rail matches average period; asymmetric velocities/waits are approximated.")
    elif actor == "elevator":
        rise = (100 * parameter if parameter else 500) * scale
        rail(add(position, [0, rise, 0]), (10 if fast else 6) * FPS * scale)
        reference.update(source_peak_offset_units=100 * parameter if parameter else 500,
                         source_vertical_units_per_frame=0 if stopped else 10 if fast else 6,
                         limitation="Deterministic normal-speed endpoints; original random mode absent.")
    elif actor == "clock_hand":
        interval = 11 if fast else 41
        rotate([0, 1, 0], -0x444 * TICKS_TO_RAD * FPS / interval)
        reference.update(source_increment_ticks=-0x444, source_min_turn_interval_frames=10 if fast else 40,
                         limitation="Average clockwise rate replaces target-yaw steps and approach timing.")
    elif actor == "spinner":
        rotate(pitch_axis, (600 if fast else 200) * TICKS_TO_RAD * FPS)
        reference.update(source_pitch_ticks_per_frame=0 if stopped else 600 if fast else 200,
                         limitation="Normal slow/fast angular rate; original random reversals absent.")
    else:
        raise static.ImportFailure(f"No collision motion adapter for {preset}")
    return result, reference


def source_commit(source):
    try:
        result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def import_ttc(source, *, scale=.01, clocks=CLOCKS, base_level=None, origin_url=None, rom=None):
    source = Path(source).resolve()
    if not source.is_dir():
        raise static.ImportFailure(f"Source checkout not found: {source}")
    if not clocks or any(clock not in CLOCKS for clock in clocks):
        raise static.ImportFailure("Clock settings must be slow, fast or stopped")
    if not math.isfinite(scale) or scale <= 0:
        raise static.ImportFailure("Scale must be finite and positive")
    if origin_url:
        parsed = urlparse(origin_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment:
            raise static.ImportFailure("--origin-url must be a plain http(s) repository URL prefix")
    ttc = source / "levels" / "ttc"
    macro_path = ttc / "areas" / "1" / "macro.inc.c"
    if base_level:
        document = json.loads(Path(base_level).read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict):
            raise static.ImportFailure("Base level must be a JSON object")
        if document.get("metadata", {}).get("source_level", "ttc") != "ttc":
            raise static.ImportFailure("Base level must be an imported TTC level")
    else:
        document = static.import_level(collision=ttc / "areas" / "1" / "collision.inc.c", source=source,
                                       level="ttc", area=1, scale=scale, script=ttc / "script.c", macro=macro_path,
                                       origin_url=origin_url)
    document = copy.deepcopy(document)
    original_variants = document.get("variants") or [{"id": "inspection", "name": "Collision inspection"}]
    if not any(variant.get("id") == "hundred_coins" for variant in original_variants):
        goal_id = "ttc_hundred_coins_reference_star"
        spawn = document.get("spawn", {}).get("position", [0, 1, 0])
        document.setdefault("collectibles", []).append({"id": goal_id, "kind": "star", "position": add(spawn, [1, 1, 0]),
            "radius": .55, "value": 1, "requires": {"coins": 100}, "variants": ["hundred_coins"],
            "spawn": {"trigger": "requirements", "at": "player"},
            "source": {"classification": "reference_behavior", "notice": "Spawns where Mario collects the 100th coin (interact_coin -> bhv_spawn_star_no_level_exit). The original star also hops out with an animation that is not modelled."}})
        original_variants.append({"id": "hundred_coins", "name": "100-Coin Star", "goal_star": goal_id})
    variants, remap = [], {}
    for original in original_variants:
        remap[original["id"]] = []
        for clock in clocks:
            variant = copy.deepcopy(original)
            label = original.get("name", original["id"])
            if label.startswith("Imported star ") and original["id"].startswith("star_"):
                try:
                    label = STAR_NAMES[int(original["id"].removeprefix("star_")) - 1]
                except (ValueError, IndexError):
                    pass
            elif original["id"] == "static":
                label = "Collision inspection"
            variant.update(id=f"{original['id']}_{clock}", name=f"{label} · clock {clock}", time_scale=1)
            variant["source_clock_setting"] = clock
            remap[original["id"]].append(variant["id"])
            variants.append(variant)
    for group in ("meshes", "platforms", "collectibles", "enemies", "hazards", "gravity_fields", "switches", "breakables"):
        for entity in document.get(group, []):
            if entity.get("variants"):
                entity["variants"] = [mapped for old in entity["variants"] for mapped in remap.get(old, [old])]
    default = document.get("default_variant", original_variants[0]["id"])
    document["default_variant"] = remap.get(default, next(iter(remap.values())))[0]
    document["variants"] = variants
    document["goals"] = [{"id": v["id"] + "_goal", "star_id": v["goal_star"], "description": v["name"]}
                         for v in variants if v.get("goal_star")]
    metadata = document.setdefault("metadata", {})
    report = metadata.setdefault("import_report", {})
    mapped = report.setdefault("mapped_objects", [])
    unsupported = report.setdefault("unsupported_records", [])
    files = document.get("provenance", {}).get("files", [])
    file_cache = {item["path"] for item in files if "path" in item}

    def remember(path):
        info = static.file_info(path, source)
        if origin_url:
            info["url"] = origin_url.rstrip("/") + "/" + quote(info["path"], safe="/")
        if info["path"] not in file_cache:
            files.append(info)
            file_cache.add(info["path"])
        return info["path"]

    for relative in ("include/macro_presets.inc.c", "include/object_constants.h", "src/game/obj_behaviors_2.c"):
        path = source / relative
        if path.is_file():
            remember(path)
    templates, completed, instances = {}, set(), 0
    floor_meshes = list(document.get("meshes", []))
    adapted_coins, switches, breakables, blue_coins = [], [], [], []
    constants = static.IntegerConstants(macro_path.read_text(encoding="utf-8-sig"))
    for number, call in enumerate(static.calls(macro_path.read_text(encoding="utf-8-sig"))):
        if not call.name.startswith("MACRO_OBJECT") or not call.args:
            continue
        preset = call.args[0]
        if preset == "macro_blue_coin_switch":
            switches.append(switch_entity(call, number, scale, constants))
            mapped.append(static.record(call, "Original macro placement; ground-pound trigger region for the blue-coin switch.",
                                        entity_ids=[switches[-1]["id"]], classification="reference_approximation"))
            completed.add(preset)
            continue
        if preset in COIN_PRESETS:
            additions = coin_adapters(call, number, scale, constants, floor_meshes)
            document.setdefault("collectibles", []).extend(additions)
            adapted_coins.extend(additions)
            if preset in BOX_PRESETS:
                breakables.append(box_entity(call, number, scale, constants))
                additions[0]["spawn"] = {"trigger": "breakable", "source": breakables[-1]["id"], "at": "source"}
            elif preset == "macro_hidden_blue_coin":
                blue_coins.append(additions[0])
            mapped.append(static.record(call, "Original macro placement with explicit coin-event / bundle reference adapter.",
                                        entity_ids=[coin["id"] for coin in additions], classification="reference_approximation"))
            completed.add(preset)
            continue
        if preset not in SPECS:
            continue
        folder, behavior_file, actor = SPECS[preset]
        collision_path = ttc / folder / "collision.inc.c"
        source_label = remember(collision_path)
        behavior_path = source / "src" / "game" / "behaviors" / behavior_file
        behavior_label = remember(behavior_path) if behavior_path.is_file() else None
        if actor == "visual_cog":
            unsupported.append(static.record(call, "Visual-only 2D cog; source collision file is blank, no collider fabricated.", source=source_label))
            completed.add(preset)
            continue
        if folder not in templates:
            meshes, omitted = static.parse_collision(collision_path.read_text(encoding="utf-8-sig"), scale)
            if not meshes:
                raise static.ImportFailure(f"Expected collision geometry in {collision_path}")
            templates[folder] = meshes
            unsupported.extend({"source": source_label, **entry} for entry in omitted)
        yaw = math.radians(constants.value(call.args[1]))
        position = [constants.value(value) * scale for value in call.args[2:5]]
        parameter = constants.value(call.args[5]) if len(call.args) > 5 else 0
        for clock in clocks:
            pose, reference = motion_reference(preset, clock, position, yaw, parameter, scale)
            for index, template in enumerate(templates[folder]):
                entity = {"id": f"ttc_{number:03d}_{folder}_{clock}_{index}",
                          "vertices": template["vertices"], "triangles": template["triangles"], "surfaces": template["surfaces"],
                          **pose, "variants": [v["id"] for v in variants if v["source_clock_setting"] == clock],
                          "source": {"macro_file": macro_path.relative_to(source).as_posix(), "macro_line": call.line,
                                     "preset": preset, "collision_file": source_label, "behavior_file": behavior_label,
                                     "position_units": [constants.value(value) for value in call.args[2:5]],
                                     "yaw_degrees": constants.value(call.args[1]), "behavior_parameter": parameter},
                          "motion_reference": reference}
                document.setdefault("meshes", []).append(entity)
        mapped.append(static.record(call, "Original collision mesh and placement with reference motion adapter.",
                                    source=source_label, clocks=list(clocks), classification="reference_approximation"))
        instances += 1
        completed.add(preset)
    # The static importer reports TTC macros as unsupported; resolved entries
    # become the more precise records above instead of contradictory omissions.
    for coin in blue_coins:
        if not switches:
            break
        nearest = min(switches, key=lambda sw: sum((a - b) ** 2 for a, b in zip(sw["position"], coin["position"])))
        coin["spawn"] = {"trigger": "switch", "source": nearest["id"], "at": "authored",
                         "lifetime_steps": BLUE_COIN_LIFETIME_STEPS}
    if switches:
        document["switches"] = switches
    if breakables:
        document["breakables"] = breakables
    report["unsupported_records"] = [entry for entry in unsupported if not (
        entry.get("source") == "macro" and entry.get("args") and entry["args"][0] in completed)]
    report["dynamic_collision_instances"] = instances
    report["dynamic_geometry_templates"] = len(templates)
    report["source_clock_settings"] = list(clocks)
    coin_source = source / "src" / "game" / "behaviors" / "coin.inc.c"
    if coin_source.is_file():
        remember(coin_source)
    report["coin_reference_entities_added"] = len(adapted_coins)
    report["coin_value_available"] = sum(coin.get("value", 1) for coin in document.get("collectibles", []) if coin.get("kind") in ("coin", "red_coin"))
    report["hundred_coin_goal"] = "Gated star spawned at the player's position when 100 coins are reached (original rule, minus the hop animation)."
    report["dynamic_event_entities"] = {"switches": len(switches), "breakables": len(breakables),
                                        "switch_linked_coins": len(blue_coins)}
    report["unsupported_records"].append({"source": "clock", "reason": "Original TTC_SPEED_RANDOM state machines and synchronized RNG are not executed; no random-clock variant is claimed."})
    document.update(id="tick_tock_clock_original", name="Tick Tock Clock — original collision + reference clock motion",
                    description="Original static and moving-object collision arrays and macro placements, with explicit deterministic reference motion and clock settings.")
    document.setdefault("provenance", {}).update(kind="local_decomp_dynamic_geometry", fidelity="original_collision_reference_motion",
        original_collision_data=True, original_movement_physics=False, exact_original_runtime=False, source_commit=source_commit(source), files=files,
        notice="Original locally read static/dynamic collision geometry and placements; deterministic reference actor motion. Original game state machines and Mario physics are not executed.")
    if rom is not None:
        rom = Path(rom)
        digest = hashlib.sha256()
        with rom.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        document["provenance"]["source_rom"] = {"filename": rom.name, "bytes": rom.stat().st_size,
            "sha256": digest.hexdigest(), "source_match_validated": False,
            "notice": "User-supplied provenance reference only. Geometry is read from the source checkout; this importer does not execute, extract or validate the ROM."}
    metadata.update(original_dynamic_geometry=True, original_dynamic_actor_behavior=False,
                    reference_motion_classification="reference_approximation", source_clock_settings=list(clocks))
    metadata["limitations"] = [
        "Original C collision arrays and macro placements are preserved in meters; original actor state machines are not executed.",
        "Rotating solids, hands, moving bars, pendulums and pit blocks use the documented deterministic reference adapters.",
        "Treadmill carry is constant per clock setting; random/master synchronization is absent.",
        "Visual-only 2D gears have blank collision files and are intentionally not fabricated as colliders.",
        "Horizontal coin offsets are original; floor projection uses static geometry only. Box coins are single value bundles released when the box is ground-pounded.",
        "Blue coins stay dormant until the switch is ground-pounded and expire after 240 steps; the 100-coin star spawns at the player when the requirement is met. Switch and box volumes are reference approximations (non-solid).",
        "Poles, camera, enemy state machines, box punches/dives and spawned-coin physics remain partial or unsupported.",
        "Mission completion and all traversability routes require validation; original collision data does not imply complete game fidelity.",
    ]
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local n64decomp/sm64 checkout")
    parser.add_argument("--output", "--out", dest="output", type=Path, required=True)
    parser.add_argument("--rom", type=Path, help="Optional local ROM reference to hash for provenance; not read as geometry or used by the simulator")
    parser.add_argument("--base-level", type=Path, help="Optional existing imported static TTC JSON; extra fields are preserved")
    parser.add_argument("--scale", type=float, default=.01)
    parser.add_argument("--clock", choices=("all", *CLOCKS), default="all")
    parser.add_argument("--origin-url", help="Optional plain repository blob URL prefix for source-file provenance")
    parser.add_argument("--force", action="store_true", help="Atomically replace an existing output file")
    args = parser.parse_args(argv)
    try:
        clocks = CLOCKS if args.clock == "all" else (args.clock,)
        document = import_ttc(args.source, scale=args.scale, clocks=clocks, base_level=args.base_level, origin_url=args.origin_url, rom=args.rom)
        static.write_atomic(args.output, document, force=args.force)
        report = document["metadata"]["import_report"]
        print(f"Wrote {args.output}: {len(document['meshes'])} collision meshes, {report['dynamic_collision_instances']} source placements, {len(document['variants'])} variants.")
        print("Motion classification: reference_approximation. Review provenance and metadata.import_report before training.")
    except (static.ImportFailure, OSError, ValueError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
