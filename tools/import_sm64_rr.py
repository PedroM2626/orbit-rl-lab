"""Import Super Mario 64 Rainbow Ride with its moving platforms from a local decompilation checkout.

The static collision, stars, coins and red coins come from `import_sm64.py`; this module adds the
object collision models and the placements in `levels/rr/script.c`, and drives them with
reference motion read from the decompiled behaviors (`src/game/behaviors/*.inc.c`):

* flying carpets (`bhvPlatformOnTrack`): start after Mario stands on them for 21 frames, follow
  their trajectory at 10 units per frame, fall at its end and reset when left alone (`trigger_delay`,
  `path_once`, `fall_gravity`, `reset_seconds`);
* octagonal platforms, the rotating bridge: constant yaw rotation;
* pendulum platforms: constant-acceleration swing approximated by a harmonic one;
* sliding (vertical) platforms: back-and-forth with 11-frame stops at both ends;
* the elevator: descends when stood on and returns when vacated (`trigger_return`);
* donut platforms: fall once stood on and come back when Mario is 10-20 m away (`collapse.respawn`);
* seesaws: SM64's tilt-towards-Mario update at 30 Hz (`kind: "seesaw"`);
* the purple switch and the tricky triangles: each press toggles a signal for 250 frames and the
  triangles swap between their two collision models (`toggle` logic, signal-gated meshes);
* poles (`poles`), flamethrowers and the rotating bridge's fire (`flame_jet` hazards) and recovery hearts.

    python tools/import_sm64_rr.py --source local_assets/sm64_source --output levels/sm64_rainbow_ride_original.json --force
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64 as static  # noqa: E402
from sm64_responses import add_game_body, add_source_player  # noqa: E402
import import_sm64_dynamic as dynamic  # noqa: E402

FPS = 30.0
TICKS_TO_RAD = math.tau / 65536.0
# Behavior speeds, in game units per frame.
TRACK_SPEED = 10.0
SLIDING_SPEED = {"vertical": 10.0}
STOP_FRAMES = 11  # `oTimer > 10` in sliding_platform_2.inc.c: eleven frames of stop at each end
CARPET_WAIT_FRAMES = 21  # `oTimer > 20` while Mario stands on the carpet
CARPET_GRAVITY = 9.0  # SET_OBJ_PHYSICS gravity -100 (hundredths of a unit per frame squared) -> 1 unit/frame^2
CARPET_RESET_FRAMES = 150 + 81  # cur_obj_wait_then_blink(150, 40): 150 idle frames, then 40 blinks of two frames
DONUT_SECONDS = 1.5  # 15 frames of shaking plus roughly a second of slow fall under Mario
DONUT_RESPAWN = [10.0, 20.0]  # the spawner creates a donut when Mario is 1000-2000 units away
FLAME_RANGE_UNITS = 95 * 15  # forward velocity 95 for a flame lifetime of 15 frames
FLAME_TRIGGER_UNITS = 2000  # `oDistanceToMario < 2000`
FLAME_FULL_FRAMES, FLAME_SHRINK_FRAMES, FLAME_REST_FRAMES = 60, 14, 61
FLAME_GROW_FRAMES = 15
FLAME_RADIUS_UNITS = 50  # hitbox radius of bhvFlamethrowerFlame
SWITCH_SCALE = 1.5  # `cur_obj_scale(1.5)` in purple_switch.inc.c scales the collision too
TRIANGLES_FRAMES = 250  # D_80331ACC[2]
SWITCH_RADIUS_UNITS = 127.5  # lateral distance Mario must be within to press it
HANDLED_BEHAVIORS = {"bhvPlatformOnTrack", "bhvOctagonalPlatformRotating", "bhvRRRotatingBridgePlatform",
                     "bhvSlidingPlatform2", "bhvSwingPlatform", "bhvRRElevatorPlatform", "bhvDonutPlatformSpawner",
                     "bhvSeesawPlatform", "bhvAnimatesOnFloorSwitchPress", "bhvFloorSwitchAnimatesObject",
                     "bhvPoleGrabbing", "bhvFlamethrower"}
FORMATION_PRESETS = {"macro_coin_line_horizontal", "macro_coin_line_horizontal_flying", "macro_coin_line_vertical_flying",
                     "macro_coin_ring_horizontal", "macro_coin_ring_horizontal_flying"}
BLUE_PRESETS = {"macro_blue_coin_switch", "macro_hidden_blue_coin"}


def bparam(expression, constants):
    """`BPARAM1(x) | BPARAM2(y)` -> integer (the decompilation packs them as bytes 1..4)."""
    expression = re.sub(r"BPARAM([1-4])\(([^()]*)\)",
                        lambda m: f"(({m[2]}) << {(4 - int(m[1])) * 8})", expression)
    return constants.value(expression) & 0xFFFFFFFF


def signed16(value):
    return value - 0x10000 if value >= 0x8000 else value


def collision_symbols(rr):
    """`rr_seg7_collision_*` symbol -> folder that defines it."""
    table = {}
    for path in sorted(rr.glob("*/collision.inc.c")):
        for match in re.finditer(r"const\s+Collision\s+(\w+)\s*\[\s*\]", path.read_text(encoding="utf-8-sig")):
            table[match[1]] = path.parent.name
    return table


def trajectories(rr):
    result = {}
    text = (rr / "areas" / "1" / "trajectory.inc.c").read_text(encoding="utf-8-sig")
    for match in re.finditer(r"const\s+Trajectory\s+(\w+)\s*\[\s*\]\s*=\s*\{(.*?)\};", text, re.S):
        points = [[int(v) for v in point] for point in
                  re.findall(r"TRAJECTORY_POS\(\s*\d+\s*,\s*/\*pos\*/\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", match[2])]
        result[match[1]] = points
    return result


def source_commit(source):
    try:
        out = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Builder:
    def __init__(self, source, scale, version, origin_url):
        self.source, self.scale, self.version, self.origin_url = Path(source).resolve(), scale, version, origin_url
        self.rr = self.source / "levels" / "rr"
        self.files, self.seen = [], set()
        self.templates = {}
        self.symbols = collision_symbols(self.rr)
        self.meshes, self.mapped, self.unsupported = [], [], []
        self.areas, self.logic = [], []
        self.poles, self.hazards, self.hearts = [], [], []

    def remember(self, path):
        info = static.file_info(path, self.source)
        if self.origin_url:
            info["url"] = self.origin_url.rstrip("/") + "/" + info["path"]
        if info["path"] not in self.seen:
            self.seen.add(info["path"])
            self.files.append(info)
        return info["path"]

    def template(self, key, path, scale=None):
        if key not in self.templates:
            text = Path(path).read_text(encoding="utf-8-sig")
            meshes, omitted = static.parse_collision(static.resolve_conditionals(text, self.version), scale or self.scale)
            if not meshes:
                raise static.ImportFailure(f"Expected collision geometry in {path}")
            self.templates[key] = (meshes, self.remember(Path(path)), omitted)
        return self.templates[key]

    def collision(self, symbol):
        folder = self.symbols.get(symbol)
        if folder is None:
            raise static.ImportFailure(f"No collision file defines {symbol}")
        return self.template(folder, self.rr / folder / "collision.inc.c")

    def add_mesh(self, entity_id, templates, position, yaw, source, **extra):
        for index, template in enumerate(templates):
            self.meshes.append({"id": entity_id if len(templates) == 1 else f"{entity_id}_{index}",
                                "vertices": copy.deepcopy(template["vertices"]), "triangles": copy.deepcopy(template["triangles"]),
                                "surfaces": list(template["surfaces"]), "position": list(position), "rotation": [0.0, yaw, 0.0],
                                "source": source, **extra})
        return entity_id

    def scaled(self, values):
        return [v * self.scale for v in values]


def import_rr(source, *, scale=.01, version="us", origin_url=None):
    builder = Builder(source, scale, version, origin_url)
    source, rr = builder.source, builder.rr
    if not rr.is_dir():
        raise static.ImportFailure(f"Rainbow Ride sources not found under {rr}")
    script_path, macro_path = rr / "script.c", rr / "areas" / "1" / "macro.inc.c"
    document = static.import_level(collision=rr / "areas" / "1" / "collision.inc.c", source=source, level="rr", area=1,
                                   scale=scale, script=script_path, macro=macro_path, origin_url=origin_url, version=version)
    builder.files = list(document["provenance"]["files"])
    builder.seen = {item["path"] for item in builder.files}
    script_text = script_path.read_text(encoding="utf-8-sig")
    constants = static.IntegerConstants(script_text)
    objects, _, _ = static.select_script_objects(script_text, "rr", 1)
    paths = trajectories(rr)
    track_paths = re.search(r"sPlatformOnTrackPaths\s*\[\s*\]\s*=\s*\{(.*?)\};",
                            (source / "src/game/behaviors/platform_on_track.inc.c").read_text(encoding="utf-8-sig"), re.S)
    track_path_names = [name.strip() for name in track_paths[1].split(",") if name.strip()]
    builder.remember(source / "src/game/behaviors/platform_on_track.inc.c")
    handled_calls, donut_spawners, switch_positions = [], [], []

    def record(call, reason, classification, **extra):
        builder.mapped.append(static.record(call, reason, classification=classification, **extra))
        handled_calls.append(call)

    for call in objects:
        if call.name not in ("OBJECT", "OBJECT_WITH_ACTS") or len(call.args) < 9:
            continue
        behavior = call.args[8].strip().lstrip("&")
        if behavior not in HANDLED_BEHAVIORS:
            continue
        units = [constants.value(v) for v in call.args[1:4]]
        position = builder.scaled(units)
        yaw_degrees = constants.value(call.args[5])
        yaw = math.radians(yaw_degrees)
        parameter = bparam(call.args[7], constants)
        second = (parameter >> 16) & 0xFF
        identifier = f"rr_{behavior.removeprefix('bhv').lower()}_{call.line:03d}"
        source_info = {"script_file": script_path.relative_to(source).as_posix(), "script_line": call.line, "behavior": behavior,
                       "position_units": units, "yaw_degrees": yaw_degrees, "behavior_parameter": parameter}
        try:
            if behavior == "bhvPlatformOnTrack":
                if (parameter >> 16) & 0x70:
                    raise static.ImportFailure("Only the carpet type of bhvPlatformOnTrack is imported")
                templates, label, _ = builder.collision("rr_seg7_collision_07029038")
                trajectory = paths[track_path_names[(parameter >> 16) & 0xF]]
                path = [builder.scaled(point) for point in trajectory]
                speed = TRACK_SPEED * FPS * scale
                motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0, "phase": 0.0, "path": path,
                          "path_speed": speed, "path_once": True, "trigger_delay": CARPET_WAIT_FRAMES / FPS,
                          "fall_gravity": CARPET_GRAVITY, "reset_seconds": CARPET_RESET_FRAMES / FPS}
                builder.add_mesh(identifier, templates, path[0], yaw, {**source_info, "collision_file": label,
                                 "trajectory": track_path_names[(parameter >> 16) & 0xF]}, motion=motion)
                record(call, "Original collision and trajectory; starts 21 frames after Mario stands on it, moves at 10 units/frame, falls at the last waypoint "
                             "and resets after 231 frames without Mario on it (its turning to follow the track and the 8-unit dip are not modelled).",
                       "reference_approximation", entity_id=identifier)
            elif behavior == "bhvOctagonalPlatformRotating":
                templates, label, _ = builder.collision("rr_seg7_collision_07029508")
                ticks = [300, -300, 600, -600][(parameter >> 24) & 0xFF]
                motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": ticks * TICKS_TO_RAD * FPS, "phase": 0.0}
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label,
                                 "yaw_ticks_per_frame": ticks}, motion=motion)
                record(call, "Original collision, placement and constant yaw rate.", "reference_behavior", entity_id=identifier)
            elif behavior == "bhvRRRotatingBridgePlatform":
                templates, label, _ = builder.collision("rr_seg7_collision_rotating_platform_with_fire")
                motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": -0x80 * TICKS_TO_RAD * FPS, "phase": 0.0}
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label,
                                 "yaw_ticks_per_frame": -0x80}, motion=motion)
                builder.hazards.append(flame_hazard(f"{identifier}_flames", position, 0.0, scale, source_info,
                                                    angular_speed=-0x80 * TICKS_TO_RAD * FPS))
                record(call, "Original collision and constant yaw rate; its flamethrower (bhv_flamethrower_loop) is a rotating flame_jet hazard.",
                       "reference_behavior", entity_id=identifier)
            elif behavior == "bhvSlidingPlatform2":
                flags = (parameter >> 16) & 0xFFFF
                index = (flags & 0x0380) >> 7
                if index not in (4, 5):
                    raise static.ImportFailure(f"Sliding platform collision index {index} is not used by Rainbow Ride")
                symbol = ("rr_seg7_collision_070295F8", "rr_seg7_collision_0702967C")[index - 4]
                templates, label, _ = builder.collision(symbol)
                length = 50 * (flags & 0x3F)
                direction = -1 if flags & 0x40 else 1
                end = [position[0], position[1] - direction * length * scale, position[2]]  # Y = home + distance * direction, distance in [-length, 0]
                pause = STOP_FRAMES / FPS
                motion = {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0, "amplitude": 0.0, "path": [position, end],
                          "path_speed": SLIDING_SPEED["vertical"] * FPS * scale, "path_loop": False,
                          "path_pauses": [{"distance": 0.0, "seconds": pause}, {"distance": length * scale, "seconds": pause}]}
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label,
                                 "travel_units": -length * direction}, motion=motion)
                record(call, "Original collision, travel length and speed; 11-frame stops at both ends (the initial wait is not modelled).",
                       "reference_behavior", entity_id=identifier)
            elif behavior == "bhvSwingPlatform":
                templates, label, _ = builder.collision("rr_seg7_collision_pendulum")
                amplitude, acceleration = 0x2000, 4.0
                frequency = math.tau / (4.0 * math.sqrt(2.0 * amplitude / acceleration) / FPS)
                motion = {"kind": "swing", "axis": [math.sin(yaw), 0, math.cos(yaw)], "speed": frequency,
                          "amplitude": amplitude * TICKS_TO_RAD, "phase": math.pi / 2}
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label,
                                 "amplitude_ticks": amplitude}, motion=motion)
                record(call, "Original collision and amplitude (0x2000); the constant-acceleration swing is approximated by a harmonic one with the same period.",
                       "reference_approximation", entity_id=identifier)
            elif behavior == "bhvRRElevatorPlatform":
                heights = [int(v) for v in re.findall(r"-?\d+", re.search(
                    r"sElevatorHeights\s*\[\s*\]\s*=\s*\{(.*?)\};",
                    (source / "src/game/behaviors/elevator.inc.c").read_text(encoding="utf-8-sig"), re.S)[1])]
                builder.remember(source / "src/game/behaviors/elevator.inc.c")
                bottom = heights[second * 3]
                templates, label, _ = builder.collision("rr_seg7_collision_elevator_platform")
                end = [position[0], bottom * scale, position[2]]
                motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0, "phase": 0.0, "path": [position, end],
                          "path_speed": 10.0 * FPS * scale, "path_once": True, "trigger_delay": 0.0, "trigger_return": True}
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label,
                                 "bottom_units": bottom}, motion=motion)
                record(call, "Original collision and heights; starts at the top, descends when stood on and returns when vacated, at its 10 units/frame top speed "
                             "(the acceleration ramp is not modelled).", "reference_approximation", entity_id=identifier)
            elif behavior == "bhvDonutPlatformSpawner":
                donut_spawners.append(call)
                text = (source / "src/game/behaviors/donut_platform.inc.c").read_text(encoding="utf-8-sig")
                builder.remember(source / "src/game/behaviors/donut_platform.inc.c")
                triples = re.findall(r"\{\s*(0x[0-9A-Fa-f]+)\s*,\s*(0x[0-9A-Fa-f]+)\s*,\s*(0x[0-9A-Fa-f]+)\s*\}", text)
                templates, label, _ = builder.collision("rr_seg7_collision_donut_platform")
                for number, triple in enumerate(triples):
                    donut = [signed16(int(v, 16)) for v in triple]
                    builder.add_mesh(f"rr_donut_{number:02d}", templates, builder.scaled(donut), 0.0,
                                     {**source_info, "collision_file": label, "position_units": donut, "spawner_index": number},
                                     collapse={"seconds": DONUT_SECONDS, "respawn": DONUT_RESPAWN})
                record(call, f"{len(triples)} original donut platform positions; each one falls {DONUT_SECONDS} s after Mario first stands on it. "
                             "Each comes back when Mario is 10-20 m from it (the spawner's 1000-2000 unit ring).", "reference_approximation",
                       entity_count=len(triples))
            elif behavior == "bhvSeesawPlatform":
                symbol = ("rr_seg7_collision_07029750", "rr_seg7_collision_07029858")[second - 5] if second in (5, 6) else None
                if symbol is None:
                    raise static.ImportFailure(f"Seesaw collision index {second} is not used by Rainbow Ride")
                templates, label, _ = builder.collision(symbol)
                builder.add_mesh(identifier, templates, position, yaw, {**source_info, "collision_file": label},
                                 motion={"kind": "seesaw", "axis": [1, 0, 0], "speed": 0.0, "phase": 0.0, "unit_scale": 1.0 / scale})
                record(call, "Original collision; the tilt runs bhv_seesaw_platform_update at 30 Hz (pitch speed up to 50 ticks/frame towards Mario, oscillate_toward 0 otherwise).",
                       "reference_behavior", entity_id=identifier)
            elif behavior == "bhvPoleGrabbing":
                height = ((parameter >> 16) & 0xFF) * 10
                builder.poles.append({"id": f"rr_pole_{call.line:03d}", "position": position, "height": height * scale, "radius": 0.8,
                                      "source": {**source_info, "hitbox_height_units": height, "hitbox_radius_units": 80}})
                record(call, "Original position and hitbox (radius 80, height 10 * parameter); grab, climb, slide, kick and let go follow act_holding_pole.",
                       "reference_approximation", entity_id=builder.poles[-1]["id"])
            elif behavior == "bhvFlamethrower":
                builder.hazards.append(flame_hazard(f"rr_flamethrower_{call.line:03d}", position, yaw, scale, source_info))
                record(call, "Original position and flame timings (bhv_flamethrower_loop): a flame_jet hazard of 14.25 m, active for 60 frames and dying out over 14 "
                             "(flame arcs and the per-flame hit boxes are approximated by a straight capsule).",
                       "reference_approximation", entity_id=builder.hazards[-1]["id"])
            elif behavior == "bhvAnimatesOnFloorSwitchPress":
                # Resolved together with the switch below.
                switch_positions.append(("triangles", call, position, yaw, source_info, second))
            elif behavior == "bhvFloorSwitchAnimatesObject":
                switch_positions.append(("switch", call, position, yaw, source_info, second))
        except static.ImportFailure as exc:
            builder.unsupported.append(static.record(call, str(exc), behavior=behavior))

    # The purple switch writes a latched signal; the tricky triangles swap collision models for 250 frames.
    triangles = [item for item in switch_positions if item[0] == "triangles"]
    switches = [item for item in switch_positions if item[0] == "switch"]
    if switches and triangles:
        _, switch_call, switch_position, _, switch_info, _ = switches[0]
        pad, pad_label, _ = builder.template("purple_switch", source / "actors/purple_switch/collision.inc.c", scale * SWITCH_SCALE)
        builder.add_mesh("rr_purple_switch", pad, switch_position, 0.0, {**switch_info, "collision_file": pad_label,
                         "scale": SWITCH_SCALE})
        top = max(v[1] for template in pad for v in template["vertices"])
        builder.areas.append({"id": "rr_purple_switch_area", "signal": "rr_switch_pressed", "shape": "cylinder",
                              "position": [switch_position[0], switch_position[1] + top - .15, switch_position[2]],
                              "size": [1.0, 1.3, 1.0], "radius": SWITCH_RADIUS_UNITS * scale, "mode": "hold", "ground_only": True,
                              "source": {"behavior": "bhvFloorSwitchAnimatesObject", "script_line": switch_call.line,
                                         "lateral_distance_units": SWITCH_RADIUS_UNITS}})
        builder.logic.append({"id": "rr_triangles_toggle", "kind": "toggle", "input": "rr_switch_pressed",
                              "output": "rr_triangles_extended", "duration": TRIANGLES_FRAMES / FPS})
        record(switch_call, "Original switch collision (scaled 1.5) and a press region within 127.5 units; each press toggles the triangles, which also retract after 250 frames.",
               "reference_approximation", entity_id="rr_purple_switch")
        builder.remember(source / "src/game/behaviors/purple_switch.inc.c")
        builder.remember(source / "src/game/behaviors/animated_floor_switch.inc.c")
        for _, call, position, yaw, info, second in triangles:
            rest, rest_label, _ = builder.collision("rr_seg7_collision_0702A6B4")
            full, full_label, _ = builder.collision("rr_seg7_collision_07029924")
            extra = {**info, "frames": "idle: FRAME4 model collision; pressed: base model collision (intermediate animation frames are skipped)"}
            builder.add_mesh("rr_triangles_idle", rest, position, yaw, {**extra, "collision_file": rest_label}, block_signal="rr_triangles_extended")
            builder.add_mesh("rr_triangles_extended", full, position, yaw, {**extra, "collision_file": full_label},
                             require_signal="rr_triangles_extended")
            record(call, "Original collision models of the idle and extended states; they swap while the toggle is on (250 frames after a press, or until the next press).",
                   "reference_approximation", entity_ids=["rr_triangles_idle", "rr_triangles_extended"])

    # Coin formations and the blue-coin switch from the macro list.
    macro_text = macro_path.read_text(encoding="utf-8-sig")
    macro_constants = static.IntegerConstants(macro_text)
    floor_meshes = list(document["meshes"])
    collectibles, ground_switches, blue_coins, formation_calls = [], [], [], []
    for number, call in enumerate(static.calls(macro_text)):
        if not call.name.startswith("MACRO_OBJECT") or call.name == "MACRO_OBJECT_END" or not call.args:
            continue
        preset = call.args[0]
        if preset in FORMATION_PRESETS:
            collectibles.extend(formation_coins(call, number, scale, macro_constants, floor_meshes))
            formation_calls.append(call)
        elif preset == "macro_recovery_heart":
            units = [macro_constants.value(v) for v in call.args[2:5]]
            builder.hearts.append({"id": f"rr_heart_{number:03d}", "position": [units[0] * scale, units[1] * scale + .25, units[2] * scale], "radius": 0.5,
                                   "source": {"preset": preset, "macro_line": call.line, "position_units": units}})
            formation_calls.append(call)
        elif preset == "macro_blue_coin_switch":
            ground_switches.append(dynamic.switch_entity(call, number, scale, macro_constants))
            formation_calls.append(call)
        elif preset == "macro_hidden_blue_coin":
            blue_coin = dynamic.coin_adapters(call, number, scale, macro_constants, floor_meshes)[0]
            collectibles.append(blue_coin)
            blue_coins.append(blue_coin)
            formation_calls.append(call)
    for coin in collectibles:
        coin["id"] = coin["id"].replace("ttc_", "rr_")
    for entity in ground_switches:
        entity["id"] = entity["id"].replace("ttc_", "rr_")
    if ground_switches:
        for coin in blue_coins:
            nearest = min(ground_switches, key=lambda s: sum((a - b) ** 2 for a, b in zip(s["position"], coin["position"])))
            coin["spawn"] = {"trigger": "switch", "source": nearest["id"], "at": "authored",
                             "lifetime_steps": dynamic.BLUE_COIN_LIFETIME_STEPS}
    for call in formation_calls:
        builder.mapped.append(static.record(call, "Original macro placement; formation offsets from coin.inc.c, ground projection on static collision only.",
                                            classification="reference_approximation"))

    handled_lines = {call.line for call in handled_calls + formation_calls}
    handled_names = {call.name for call in handled_calls}
    report = document["metadata"]["import_report"]
    report["unsupported_records"] = [
        entry for entry in report["unsupported_records"]
        if not (entry.get("line") in handled_lines and entry.get("macro") in ({"OBJECT", "OBJECT_WITH_ACTS"} | {c.name for c in formation_calls})
                and (entry.get("args", [""] * 9)[8 if str(entry.get("macro", "")).startswith("OBJECT") else 0]
                     in HANDLED_BEHAVIORS | FORMATION_PRESETS | BLUE_PRESETS | {"macro_recovery_heart"}))]
    report["unsupported_records"].extend(builder.unsupported)
    report["mapped_objects"].extend(builder.mapped)
    report["dynamic_collision_instances"] = len(builder.meshes)
    report["moving_or_gated_meshes"] = sum(1 for m in builder.meshes if m.get("motion") or m.get("collapse") or m.get("require_signal") or m.get("block_signal"))
    report["unmapped_by_design"] = [
        "Carpet turning along the track and the 8-unit dip", "Elevator acceleration ramp", "The individual flames and their hit boxes (a straight capsule replaces them)",
        "Donut falling physics and explosion", "The intermediate frames of the tricky-triangle animation",
        "Enemies (Chuckya, Lakitus, Fly Guy, fire spitters, circling amps, Bob-omb buddy), 1-up mushrooms and lives, exclamation boxes, the cannon, the cruiser wings"]
    document["collectibles"].extend(collectibles)
    if builder.poles:
        document["poles"] = builder.poles
    if builder.hearts:
        document["hearts"] = builder.hearts
    if builder.hazards:
        document["hazards"] = list(document.get("hazards") or []) + builder.hazards
    if ground_switches:
        document["switches"] = ground_switches
    document["meshes"].extend(builder.meshes)
    if builder.areas:
        document["switch_areas"] = builder.areas
        document["signal_logic"] = builder.logic
    # Bounds must contain every path and platform.
    points = [list(m["position"]) for m in builder.meshes]
    for mesh in builder.meshes:
        reach = max((math.dist(v, [0, 0, 0]) for v in mesh["vertices"]), default=0)
        points += [[p[0] + dx * reach, p[1] + dy * reach, p[2] + dz * reach] for p in
                   [mesh["position"]] + (mesh.get("motion") or {}).get("path", []) for dx, dy, dz in ((1, 1, 1), (-1, -1, -1))]
    points += [c["position"] for c in collectibles]
    bounds = document["bounds"]
    bounds["min"] = [min(bounds["min"][i], min(p[i] for p in points) - 5) for i in range(3)]
    bounds["max"] = [max(bounds["max"][i], max(p[i] for p in points) + 5) for i in range(3)]
    document.update(id="rainbow_ride_original", name="Rainbow Ride — original collision, platforms and reference motion",
                    description="Original static and platform collision with the reference motion of the carpets, octagons, pendulums, lifts, donuts and the switch-driven triangles.")
    document["provenance"].update(kind="local_decomp_dynamic_geometry", fidelity="original_collision_reference_motion",
                                  original_collision_data=True, original_movement_physics=False, exact_original_runtime=False,
                                  source_commit=source_commit(source), files=builder.files,
                                  notice="Original locally read static and object collision plus placements; deterministic reference motion derived from the decompiled behaviors. Mario's movement is the framework's mario64 profile.")
    metadata = document["metadata"]
    metadata.update(original_dynamic_geometry=True, original_dynamic_actor_behavior=False,
                    reference_motion_classification="reference_approximation")
    metadata["limitations"] = [
        "Object collision models, placements and trajectories are original; actor state machines are replaced by reference motion (see import_report.mapped_objects).",
        "Not simulated: Chuckya, Lakitus, Fly Guy, fire spitters, amps, 1-ups and lives, boxes, the cannon, the camera and the warps (the fading warps at the top).",
        "Reference approximations: carpets move at a constant 10 units/frame and do not turn; the elevator has no acceleration ramp; flames are straight capsules; donuts vanish 1.5 s after the first contact.",
        "Reachability of the five stars with the framework's physics has not been verified.",
    ]
    return document


def flame_hazard(identifier, position, yaw, scale, source_info, angular_speed=0.0):
    """`bhvFlamethrower` (and the rotating bridge's flames): a periodic flame_jet hazard from the object's position."""
    return {"id": identifier, "kind": "flame_jet", "position": list(position), "size": [1.0, 1.0, 1.0], "rotation": [0.0, yaw, 0.0],
            "flame_jet": {"range": FLAME_RANGE_UNITS * scale, "radius": FLAME_RADIUS_UNITS * scale,
                          "trigger_distance": FLAME_TRIGGER_UNITS * scale, "grow_seconds": FLAME_GROW_FRAMES / FPS,
                          "full_seconds": FLAME_FULL_FRAMES / FPS, "shrink_seconds": FLAME_SHRINK_FRAMES / FPS,
                          "rest_seconds": FLAME_REST_FRAMES / FPS, "angular_speed": angular_speed},
            "source": {**source_info, "classification": "reference_approximation"}}


def formation_coins(call, number, scale, constants, floor_meshes):
    """Coin formations from `coin.inc.c` (`spawn_coin_in_formation`): offsets in game units, rotated by the macro's yaw."""
    preset = call.args[0]
    units = [constants.value(v) for v in call.args[2:5]]
    yaw = math.radians(constants.value(call.args[1]))
    flying = preset.endswith("_flying")
    if preset.startswith("macro_coin_line_horizontal"):
        offsets, ground = [(0, 0, 160 * (i - 2)) for i in range(5)], not flying
    elif preset.startswith("macro_coin_line_vertical"):
        offsets, ground = [(0, int(160 * i * 0.8), 0) for i in range(5)], False
    else:  # horizontal ring: sin/cos of (index << 13) 16-bit angle units = 45 degrees
        offsets = [(round(math.sin(i * math.pi / 4) * 300), 0, round(math.cos(i * math.pi / 4) * 300)) for i in range(8)]
        ground = not flying
    result = []
    for index, (dx, dy, dz) in enumerate(offsets):
        x = units[0] + dx * math.cos(yaw) + dz * math.sin(yaw)
        z = units[2] - dx * math.sin(yaw) + dz * math.cos(yaw)
        point = [x * scale, (units[1] + dy) * scale, z * scale]
        resolved = None
        if ground:
            floor = dynamic.static_floor_height(floor_meshes, point[0], point[2], point[1] + 300 * scale)
            if floor is not None:
                point[1], resolved = floor, "static_collision_reference"
            else:
                resolved = "unresolved_macro_height_reference"
        result.append({"id": f"rr_coin_formation_{number:03d}_{index}", "kind": "coin", "position": point, "radius": .34, "value": 1,
                       "source": {"preset": preset, "macro_line": call.line, "position_units": units, "formation_index": index,
                                  "local_offset_units": [dx, dy, dz], "ground_projection": resolved or "none (flying)",
                                  "classification": "reference_approximation"}})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="Local n64decomp/sm64 checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", choices=sorted(static.VERSIONS), default="us", help="Game version for #ifdef VERSION_* blocks")
    parser.add_argument("--scale", type=float, default=.01)
    parser.add_argument("--origin-url", help="Optional plain repository blob URL prefix for source-file provenance")
    parser.add_argument("--active-enemies",action="store_true",help="Add reference AI for decoded enemy placements")
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player as the game does (player_physics.n64_body) instead of with the approximations")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        document = import_rr(args.source, scale=args.scale, version=args.version, origin_url=args.origin_url)
        add_source_player(document, args.source, args.scale)
        if args.game_body:
            add_game_body(document)
        if args.active_enemies:
            from enemy_ai_catalog import add_n64_actors
            add_n64_actors(document)
            document["id"] += "_active"
            document["name"] += " / Active"
        static.write_atomic(args.output, document, force=args.force)
        report = document["metadata"]["import_report"]
        print(f"Wrote {args.output}: {len(document['meshes'])} meshes ({report['moving_or_gated_meshes']} moving, collapsing or gated), "
              f"{len(document['collectibles'])} collectibles.")
    except (static.ImportFailure, OSError, ValueError, KeyError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
