"""Import Super Mario Sunshine secret courses (`*_ex*.szs`) from a local disc image.

Reads the user's own image (plain ISO or Dolphin RVZ) without modifying it and
writes one level JSON per course. This imports original collision, placements
and the rules the scene data states explicitly; it does not run the game's code
(Strollin' Stu markers, 1-ups and rail-following lifts are imported; other enemies and moving objects are not; water and FLUDD are approximations).

    python tools/import_sunshine.py --image "roms/Super Mario Sunshine (...).rvz" --all-secret --output-dir levels
    python tools/import_sunshine.py --image IMAGE --scene dolpic_ex0 --output levels/sms_dolpic_ex0_original.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from galaxy_formats import decompress, rarc_files  # noqa: E402
from gc_image import FileSystem, Image  # noqa: E402
import sms_params  # noqa: E402
import sms_equipment  # noqa: E402
import sms_timing  # noqa: E402

SCALE = 0.01  # game units -> meters (Mario is ~160 units tall)
CONTROL_HZ = 30
WIRE_TABLE = "ワイヤーキューブテーブル"
FENCE_OBJECTS = {"Fence", "FenceRevolve", "FenceInner", "FenceWaterH", "FenceWaterV", "RailFence"}
TREE_OBJECTS = {"Palm", "PalmOugi", "PalmSago", "PalmNatume", "BananaTree"}
BODY_OFFSET = 0.55  # the simulator body is centered above Mario's feet position
WORLDS = {"bia": "Bianco Hills", "bianco": "Bianco Hills", "rico": "Ricco Harbor", "ricco": "Ricco Harbor",
          "mam": "Gelato Beach", "mamma": "Gelato Beach", "pinna": "Pinna Park",
          "sirena": "Sirena Beach", "mare": "Noki Bay", "monte": "Pianta Village",
          "dolpic": "Delfino Plaza", "coro": "Corona", "airport": "Delfino Airstrip"}
MAIN_COURSE_SCENES = (
    "dolpic0",
    "bianco0",
    "ricco0",
    "mamma0",
    "pinnaBeach0",
    "pinnaParco0",
    "sirena0",
    "mare0",
    "monte0",
)
# BGType (low 12 bits) behaviour, from doldecomp/sms include/Map/MapData.hpp.
WATER_TYPES = {0x100, 0x101, 0x102, 0x103}  # water surfaces: imported as `water` (swimming approximated), not as collision
PHASE_THROUGH = {0x400, 0x201, 0x203}       # only Mario / warps phase through
DEATH_TYPES = {0x800, 0x801}
# jump.prm mGravity (1.0 unit per update) at 0.3 m/s per unit and 120 updates per second; see docs/IMPORT_SUNSHINE.md.
SUNSHINE_GRAVITY = 36.0
# Objects that only make sense with FLUDD: their presence means Mario carries it in this course.
FLUDD_OBJECTS = {"WaterRecoverObj", "NozzleBox", "TurboNozzleDoor", "MapObjWaterSpray", "WaterHitPictureHideObj", "WaterHitHideObj"}
NOZZLE_ITEMS = {"normal_nozzle_item": "hover", "rocket_nozzle_item": "rocket", "back_nozzle_item": "turbo"}
REFILL_RADIUS_M = 1.5
RED_COIN_VALUE = 2
RED_COINS_FOR_SHINE = 8  # a red-coin Shine needs all eight (Super Mario Wiki)
HUNDRED_COINS = 100
BLUE_COIN_NOTE = "Blue coins have their own counter; they do not count toward the 100-coin Shine (Super Mario Wiki)."
# MarNameRefGen_MapObj.cpp maps these names to TRollBlock, including the
# differently named Geta/Umaibou shapes. Kamaboko is a TNormalLift, not a roll.
ROLL_OBJECTS = {"RollBlock", "RollBlockR", "RollBlockY", "RollBlockB", "Umaibou", "GetaGreen", "GetaOrange"}


class ImportFailure(ValueError):
    pass


def secret_scenes(fs):
    return sorted(p.rsplit("/", 1)[-1][:-4] for p in fs.list("data/scene/") if re.search(r"_ex\d+\.szs$", p))


def parse_col(data, scale=SCALE, water=None, values=False):
    """Return (vertices, triangles, surfaces, skipped) from a Sunshine `.col` file.

    Water surfaces never become collision; when a list is passed as `water`, their triangles are
    appended to it as three [x, y, z] vertices each. `values` keeps the number a group gives each
    triangle (`TMapCollisionGroup::mAdditionalDatas`), such as the speed of a launch pad, as `@number`.
    """
    if len(data) < 16:
        raise ImportFailure("collision file is too short")
    vertex_count, vertex_offset, group_count, group_offset = struct.unpack_from(">4I", data, 0)
    if vertex_offset + 12 * vertex_count > len(data) or group_offset + 24 * group_count > len(data):
        raise ImportFailure("collision header points outside the file")
    vertices = [[c * scale for c in struct.unpack_from(">3f", data, vertex_offset + 12 * i)] for i in range(vertex_count)]
    triangles, surfaces, skipped = [], [], {}
    for g in range(group_count):
        kind, count, _flags, _pad, index_offset = struct.unpack_from(">HHHHI", data, group_offset + 24 * g)
        value_offset, = struct.unpack_from(">I", data, group_offset + 24 * g + 20)
        base = kind & 0x0FFF
        if index_offset + 6 * count > len(data):
            raise ImportFailure("collision group indices point outside the file")
        if base in WATER_TYPES or base in PHASE_THROUGH:
            skipped[f"0x{kind:04X}"] = skipped.get(f"0x{kind:04X}", 0) + count
            if water is not None and base in WATER_TYPES:
                for t in range(count):
                    a, b, c = struct.unpack_from(">3H", data, index_offset + 6 * t)
                    if max(a, b, c) >= vertex_count:
                        raise ImportFailure("water triangle references a missing vertex")
                    water.append([vertices[a], vertices[b], vertices[c]])
            continue
        surface = "SURFACE_DEATH_PLANE" if base in DEATH_TYPES else f"SMS_BG_0x{kind:04X}"
        for t in range(count):
            a, b, c = struct.unpack_from(">3H", data, index_offset + 6 * t)
            if max(a, b, c) >= vertex_count:
                raise ImportFailure("collision triangle references a missing vertex")
            triangles.append([a, b, c])
            value = 0
            if values and value_offset:
                value, = struct.unpack_from(">H", data, value_offset + 2 * t)
            surfaces.append(f"{surface}@{value}" if value and base not in DEATH_TYPES else surface)
    return vertices, triangles, surfaces, skipped


RAIL_NODE_BYTES = 0x44
# Collision file stems per map-object key (`TMapObjData` tables in the Sunshine decompilation's MapObjInit.cpp).
MAPOBJ_COLLISIONS = json.loads((Path(__file__).resolve().parent / "data" / "sms_mapobj_collisions.json").read_text(encoding="utf-8"))
NORMAL_LIFT_OBJECTS = {"NormalLift", "EXKickBoard", "Kamaboko", "Uirou", "Castella", "Hikidashi"}
RAIL_BLOCK_OBJECTS = {"RailBlock", "RailBlockB", "RailBlockR", "RailBlockY", "EXRollCube"}
RAIL_OBJECTS = NORMAL_LIFT_OBJECTS | RAIL_BLOCK_OBJECTS
# MarNameRefGen_MapObj creates TWoodBlock, a TNormalLift subclass, for both names. Only named graphs move;
# "(null)" instances keep their static collision.
WOOD_BLOCK_OBJECTS = {"WoodBlock", "YoshiBlock"}
POLE_NORMAL_DAMAGE_RADIUS = 10.0  # PoleNormal_hit_data_table in MapObjInit.cpp, scene units
# npc/npcnormal.prm on the disc: mSLThrowTalkAcceptDist, mSLThrowTalkAcceptHeight, mSLThrowStartFrame.
THROW_TALK_DISTANCE, THROW_TALK_HEIGHT, THROW_START_FRAME = 200.0, 150.0, 40
# sBaseActionFlagTable in NpcInitActionData.cpp; bits 0x1, 0x400 and 0x800 stop an NPC turning to talk.
MONTE_ACTION_FLAGS = (0, 1, 2, 16, 32, 33, 0x80, 0x88, 0x40, 0, 0, 4, 0x1080,
                      0, 2, 16, 32, 8, 10, 0x18, 0x28, 0x80, 0, 0x400, 0x4088)
CONTAINER_TYPES = {"IdxGroup", "GroupObj"}
LIFT_SPEED_UNITS = 1.0  # TNormalLift starts at 1 unit/frame; the next node's mYaw replaces it.
# TFruitsBoat (src/Enemy/fruitsboat.cpp): factory name -> collision, hit radius and hit height in scene units.
FRUIT_BOATS = {"FruitsBoat": ("fruitsboat/shipdolpic.col", 850.0, 600.0),
               "FruitsBoatB": ("fruitsboatb/shipdolpic2.col", 750.0, 480.0)}
FRUIT_BOAT_MANAGERS = {"FruitsBoatManager", "FruitsBoatManagerB"}
# TMapObjWave::load (src/MoveBG/MapObjWave.cpp): X and Z wave amplitudes by stage number; other stages use the default.
WAVE_AMPLITUDES = {3: (25.0, 20.0), 30: (25.0, 20.0), 4: (40.0, 30.0), 9: (10.0, 15.0), 52: (10.0, 15.0)}
WAVE_AMPLITUDE_DEFAULT = (30.0, 25.0)
# `doldecomp/sms src/MoveBG/MapObjFloat.cpp` `param_table[]`:
# (lean_rate, restore_rate, max_tilt_rad, half_width_x, half_width_z, push_dip)
FLOAT_ON_SEA_PARAMS = {
    "riccoship": (0.01, 0.01, 0.5, 150.0, 400.0, 40.0),
    "ukisima": (0.01, 0.01, 0.1, 150.0, 400.0, 40.0),
    "buoy": (0.01, 0.01, 0.2, 100.0, 100.0, 40.0),
    "riccolog": (0.01, 0.01, 0.25, 100.0, 100.0, 40.0),
    "riccoyachtl": (0.001, 0.005, 0.1, 250.0, 400.0, 40.0),
    "riccoyachts": (0.001, 0.005, 0.15, 250.0, 400.0, 40.0),
    "riccoboatl": (0.001, 0.005, 0.08, 250.0, 400.0, 40.0),
    "riccoboats": (0.001, 0.005, 0.05, 250.0, 400.0, 40.0),
    "riccoshiplog": (0.0, 0.0, 0.0, 1000.0, 500.0, 100.0),
    "riccoshipdol": (0.0, 0.0, 0.0, 1000.0, 500.0, 100.0),
    "marewaterjump": (0.01, 0.01, 0.3, 150.0, 400.0, 40.0),
}
FLOAT_ON_SEA_DEFAULT = (0.01, 0.01, 0.2, 150.0, 400.0, 40.0)
ENEMY_TYPES = {"HamuKuri", "HaneHamuKuri", "HaneHamuKuri2"}  # Strollin' Stu and its winged variants
EXTRA_ENEMY_TYPES = {
    "HamukuriLauncher": ("goomba", 0.55, 1, "Reference periodic Strollin' Stu launcher adapter (doldecomp/sms src/Enemy/hamukuri.cpp); dynamic spawning and original AI are not ported."),
    "SamboHead": ("goomba", 0.65, 1, "Reference Pokey Head adapter (doldecomp/sms src/Enemy/samboHead.cpp); original sand-burst AI and water reactions are not ported."),
    "Yumbo": ("goomba", 0.70, 2, "Reference Yumbo enemy adapter (doldecomp/sms); original AI and animations are not ported."),
    "TabePuku": ("goomba", 0.75, 1, "Reference Cheep-Cheep (TabePuku) adapter (doldecomp/sms); original water-chase and swallow AI are not ported."),
    "TobiPukuLaunchPad": ("goomba", 0.60, 1, "Reference jumping Cheep-Cheep launch pad adapter (doldecomp/sms); periodic fish arc spawning is not ported."),
    "MoePukuLaunchPad": ("goomba", 0.60, 1, "Reference fiery Cheep-Cheep launch pad adapter (doldecomp/sms); periodic burning fish spawning is not ported."),
}
ONE_UP_TYPES = {"Mushroom1upX", "Mushroom1up"}


def parse_rails(data):
    """Read positions, connection indices, flags and all four u16 parameters.

    The table starts with 12-byte entries (node count, name offset, node-data offset) ended by an all-zero
    entry; a node is 0x44 bytes: three s16 coordinates, a u32 flags word at 0x8 and the u16 speed `mSpeed` at 0x12
    (0xFFFF keeps the previous speed). TNormalLift instead uses mYaw at 0xE;
    mPitch at 0xC is its 0x800 stop, mRoll at 0x10 its 0x1000 reset delay.
    """
    rails, cursor = {}, 0
    while cursor + 12 <= len(data):
        count, name_offset, data_offset = struct.unpack_from(">3I", data, cursor)
        if count == 0 and name_offset == 0:
            break
        cursor += 12
        end = data.index(b"\0", name_offset)
        name = data[name_offset:end].decode("ascii", "replace")
        nodes = []
        for i in range(count):
            base = data_offset + i * RAIL_NODE_BYTES
            if base + RAIL_NODE_BYTES > len(data):
                raise ImportFailure("rail node points outside scene.ral")
            x, y, z = struct.unpack_from(">3h", data, base)
            connections, = struct.unpack_from(">H", data, base + 6)
            if connections > 8:
                raise ImportFailure("rail node has more than eight connections")
            edges = list(struct.unpack_from(f">{connections}H", data, base + 0x14))
            if any(edge >= count for edge in edges):
                raise ImportFailure("rail connection points outside its graph")
            pitch, yaw, roll, speed = struct.unpack_from(">4H", data, base + 0xC)
            nodes.append({"position": [x, y, z], "flags": struct.unpack_from(">I", data, base + 8)[0],
                          "connections": edges, "pitch": pitch, "yaw": yaw, "roll": roll, "speed": speed})
        rails[name] = nodes
    return rails


def rail_name(obj):
    """The rail a `TMapObjBase`-style object follows: a length-prefixed string right after its key."""
    rest, key = obj["rest"], obj["key"]
    if not key:
        return None
    index = rest.find(key.encode("ascii"))
    tail = rest[index + len(key):] if index >= 0 else b""
    if len(tail) >= 3 and tail[0] == 0 and 1 <= tail[1] <= 40:
        name = tail[2:2 + tail[1]]
        if re.fullmatch(rb"[A-Za-z0-9_]+", name):
            return name.decode("ascii")
    return None


def normal_lift_motion(nodes, *, spline=False):
    """TNormalLift: mYaw speed, mPitch wait, graph links and recycle flags."""
    if len(nodes) < 2:
        return None
    if any(not 1 <= len(node["connections"]) <= 2 for node in nodes):
        raise ImportFailure("NormalLift requires a linear or degree-two graph; branching/spline routing is not ported")
    if any(node["flags"] & ~(0x80 | 0x100 | 0x800 | 0x1000) for node in nodes):
        raise ImportFailure("NormalLift has unported rail-node flags")
    return {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0,
            "normal_lift": {"unit_scale": SCALE, **({"spline": True} if spline else {}), "nodes": [
                {**{key: node[key] for key in ("connections", "flags", "pitch", "yaw", "roll")},
                 "position": scaled(node["position"])} for node in nodes]}}


def cloud_breath(files):
    """The sizes a cloud's model goes through while it waits: `cloud_wait.bck`, a frame every two updates."""
    from calibrate_motion import sample, tracks
    data = files.get("mapobj/cloud_wait.bck")
    if data is None:
        return []
    frames, joints, _ = tracks(data, 1)
    return [[sample(joints[0][axis], frame) for axis in (0, 3, 6)] for frame in range(frames)]


def rail_block_motion(nodes):
    """TRailBlock: per-destination mSpeed and relative RPH rotations."""
    if len(nodes) < 2:
        return None
    if any(not 1 <= len(node["connections"]) <= 2 for node in nodes):
        raise ImportFailure("RailBlock requires a linear or degree-two graph; branching/spline routing is not ported")
    if any(node["flags"] & ~(0x80 | 0x100 | 0x1000) for node in nodes):
        raise ImportFailure("RailBlock has unported rail-node flags")
    return {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0,
            "rail_block": {"unit_scale": SCALE, "nodes": [
                {**{key: node[key] for key in ("connections", "flags", "pitch", "yaw", "roll", "speed")},
                 "position": scaled(node["position"])} for node in nodes]}}


def ride_cloud_motion(nodes=None, *, spline=False, water_radius=3.0):
    """Source TRideCloud: graph, cushion and water growth, including S_ splines."""
    spec = {"unit_scale": SCALE, "water_radius": water_radius}
    if nodes is not None:
        if not nodes or any(len(n["connections"]) > 8 or any(i < 0 or i >= len(nodes) for i in n["connections"]) for n in nodes):
            raise ImportFailure("RideCloud has an invalid graph")
        result = []
        for index, node in enumerate(nodes):
            connections = list(node["connections"])
            if node["flags"] & 0x8:
                connections = [i for i in connections if not nodes[i]["flags"] & 0x4]
            if node["flags"] & 0x200:
                connections = [i for i in connections if i >= index]
            result.append({**{key: node[key] for key in ("flags", "pitch", "yaw", "roll")},
                           "connections": connections, "position": scaled(node["position"])})
        spec["rail"] = {"unit_scale": SCALE, "nodes": result}
        if spline:
            spec["spline"] = True
    return {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0, "ride_cloud": spec}


def sand_block_motion(initial_scale):
    """TSandBlock's static members: wait 0x28, gone 0x190, shrink .0075, restore .075, minimum .05."""
    return {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0,
            "sand_block": {"initial_scale": initial_scale, "wait_frames": 40, "shrink_per_frame": 0.0075,
                           "minimum_scale": 0.05, "gone_frames": 400, "restore_per_frame": 0.075}}


def fruit_boat(obj, files, stage):
    """An anchored TFruitsBoat as a mesh, or None when its graph or collision is not covered.

    TFruitsBoat::load reads the manager and the graph name. With the "(null)" graph the wander nerve returns at
    once, so the hull stays at its placement; moveObject still pitches it with the sea and rocks it under Mario.
    """
    path, radius, height = FRUIT_BOATS[obj["type"]]
    if not obj["rest"].endswith(b"\x00\x06(null)") or path not in files:
        return None
    vertices, triangles, surfaces, _ = parse_col(files[path])
    sx, sy, sz = obj["scale"]
    if (sx, sy, sz) != (1.0, 1.0, 1.0) or obj["rotation"][0] or obj["rotation"][2]:
        return None
    amplitude = WAVE_AMPLITUDES.get(stage, WAVE_AMPLITUDE_DEFAULT) if "map/map/wave.bti" in files else (0.0, 0.0)
    return {"id": f"{obj['id']}_collision", "vertices": vertices, "triangles": triangles, "surfaces": surfaces,
            "position": scaled(obj["position"]), "rotation": native_rotation(obj["rotation"]),
            "source": {"class": obj["type"], "name": obj["name"], "collision_file": path, "offset": obj["offset"],
                       "fruit_boat": {"reference": "doldecomp/sms src/Enemy/fruitsboat.cpp and src/MoveBG/MapObjWave.cpp",
                                      "stage": stage,
                                      "notice": "Anchored hull (null graph): 30 Hz sea pitch, landing push, rocking limit and the one-frame collision delay while Mario is near. The game draws the wave phase at random; this level starts it at zero. Sound, shadow, water currents and the other floating objects are not ported."}},
            "motion": {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0,
                       "fruit_boat": {"unit_scale": SCALE, "wave_amplitude": list(amplitude), "wave_phase": [0.0, 0.0],
                                      "attack_radius": radius, "attack_height": height}}}


def roll_motion(obj, hz=CONTROL_HZ):
    """TRollBlock::load/control/calcRootMatrix: base rotation times local Rz.

    The scene stores signed hundredths of a degree per actor update: 120 a second in the game, and
    30 in the levels verified before that was measured.
    Native motion pre-multiplies a world-axis rotation, so rotate local +Z by
    the existing base orientation to obtain an equivalent world axis.
    """
    payload = obj["after_key"]
    if len(payload) < 4:
        raise ImportFailure(f"{obj['id']}: missing TRollBlock angular speed")
    raw, = struct.unpack_from(">i", payload)
    # TRollBlock::calcRootMatrix spins about local Z of the MsMtxSetXYZRPH base.
    matrix = game_matrix(obj["rotation"])
    axis = [matrix[i][2] for i in range(3)]
    return {"kind": "rotate", "axis": axis, "speed": math.radians(raw * 0.01) * hz}, raw


def scan_nodes(scene, wanted=None):
    """Find JDrama nodes by their header (size, hash, type name, hash, name)."""
    nodes = []
    for offset in range(0, len(scene) - 12):
        (size,) = struct.unpack_from(">I", scene, offset)
        if not 12 <= size <= len(scene) - offset:
            continue
        _hash, length = struct.unpack_from(">HH", scene, offset + 4)
        if not 2 <= length <= 40:
            continue
        kind = scene[offset + 8:offset + 8 + length]
        if not re.fullmatch(rb"[A-Za-z][A-Za-z0-9_]*", kind):
            continue
        kind = kind.decode("ascii")
        if wanted is not None and kind not in wanted:
            continue
        cursor = offset + 8 + length
        _hash2, name_length = struct.unpack_from(">HH", scene, cursor)
        if cursor + 4 + name_length > offset + size:
            continue
        name = scene[cursor + 4:cursor + 4 + name_length].decode("shift_jis", "replace")
        nodes.append({"offset": offset, "size": size, "type": kind, "name": name,
                      "payload": scene[cursor + 4 + name_length:offset + size]})
    return nodes


def decode_object(node):
    """TMapObjBase-style payload: position, rotation (degrees), scale, label, class data."""
    # JDrama groups contain child records, not a TActor transform. A child's
    # model key can otherwise make the parent's arbitrary bytes look like a
    # finite transform and manufacture an enormous duplicate collision mesh.
    if node["type"] in CONTAINER_TYPES:
        return None
    payload = node["payload"]
    if len(payload) < 38:
        return None
    transform = struct.unpack_from(">9f", payload, 0)
    if not all(math.isfinite(v) for v in transform):
        return None
    (length,) = struct.unpack_from(">H", payload, 36)
    if 38 + length > len(payload):
        return None
    rest = payload[38 + length:]
    key = None
    for match in re.finditer(rb"\x00([\x03-\x30])([A-Za-z_][A-Za-z0-9_]*)", rest):
        if len(match.group(2)) == match.group(1)[0]:
            key = match.group(2).decode("ascii")
            end = match.end()
            break
    else:
        end = 0
    return {"id": f"{node['type'].lower()}_{node['offset']}", "type": node["type"], "name": node["name"],
            "position": list(transform[0:3]), "rotation": list(transform[3:6]), "scale": list(transform[6:9]),
            "key": key, "after_key": rest[end:], "rest": rest, "offset": node["offset"]}


def pole_actor(obj):
    """A climbable PoleNormal MapObjBase, or None.

    PoleNormal_data sets MAP_OBJ_FLAG_LOAD_HIT_HEIGHT, so TMapObjBase::load reads
    one trailing f32 as the attack/damage height. Its hit table has damage
    radius 10, scaled by max(scale.x, scale.z) in setObjHitData.
    """
    name = b"\x00\x0aPoleNormal"
    at = obj["rest"].find(name) if obj["type"] == "MapObjBase" else -1
    if at < 0 or len(obj["rest"]) < at + len(name) + 4:
        return None
    height, = struct.unpack_from(">f", obj["rest"], at + len(name))
    if not (math.isfinite(height) and height > 0):
        raise ImportFailure(f"{obj['id']}: PoleNormal has no positive hit height")
    radius = POLE_NORMAL_DAMAGE_RADIUS * max(abs(obj["scale"][0]), abs(obj["scale"][2]))
    return {"id": obj["id"], "position": scaled(obj["position"]), "height": height * SCALE,
            "radius": radius * SCALE}


def wires(tables):
    """The wires of a scene: TMapWireManager::load makes one of each box of the wire table."""
    table = next((n for n in scan_nodes(tables, {"CubeGeneralInfoTable"}) if n["name"] == WIRE_TABLE), None)
    if table is None:
        return []
    found = []
    for node in scan_nodes(tables, {"CubeGeneralInfo"}):
        if not table["offset"] < node["offset"] < table["offset"] + table["size"]:
            continue
        values = struct.unpack_from(">9f", node["payload"])
        # TCubeGeneralInfo::load gives the sizes in metres already.
        size = [abs(v) for v in values[6:9]]
        if all(math.isfinite(v) for v in values) and min(size) > 0 and size[2] > 2:
            found.append({"id": f"wire_{node['offset']}", "position": scaled(values[:3]),
                          "rotation": list(values[3:6]), "size": size})
    return found


# EPollutionType (Map/PollutionLayer.hpp). Of the others, the real courses use none.
GOOP_KINDS = {1: "fire", 2: "slip", 4: "electric"}
GOOP_EDGE = 50  # TPollutionManager::mEdgeAlpha


def runs(values):
    """Pairs of how many and which value."""
    packed = []
    for value in values:
        if packed and packed[-1] == value:
            packed[-2] += 1
        else:
            packed += [1, value]
    return packed


def i8_rows(data, width, height):
    """The rows of an I8 texture, which is stored in blocks of eight by four."""
    return [data[(z // 4 * (width // 8) + x // 8) * 32 + z % 4 * 8 + x % 8] for z in range(height) for x in range(width)]


def goop_stamp(texture):
    """`clean.bti` or `pollute.bti`: how much of a stamp each of its points puts down."""
    width, height = struct.unpack_from(">2H", texture, 2)
    if texture[0] != 1 or (width, height) != (64, 64):
        raise ImportFailure("the goop stamps are not 64 x 64 I8 textures")
    return runs(i8_rows(texture[struct.unpack_from(">I", texture, 28)[0]:], width, height))


def goop_layers(files):
    """The goop lying on the ground: TPollutionManager::initPollutionInfo and TPollutionLayer::initTexImage. Goop on walls and
    on water, of which he takes no harm, is left out."""
    table, layers = files.get("map/ymap.ymp"), []
    if table is None:
        return layers
    count, start = struct.unpack_from(">HxxI", table)
    for index in range(count):
        kind, _, plane, base, cell, left, top, right, bottom, wide, high, _, depths = struct.unpack_from(
            ">3Hxx6f2HII", table, start + index * 0x2C)
        picture = files.get(f"map/pollution/pollution{index:02d}.bmp")
        if plane not in (0, 1) or kind not in GOOP_KINDS or picture is None:
            continue
        width, height = 1 << wide, 1 << high
        depth = i8_rows(table[depths:depths + width * height], width, height)
        amount = []
        for z in range(height):
            for x in range(width):
                value = picture[0x436 + x + width * (height - 1 - z)]
                if value and depth[z * width + x] < 0xFF:
                    edges = sum(0 <= x + dx < width and 0 <= z + dz < height and depth[(z + dz) * width + x + dx] == 0xFF
                                for dz in (-1, 0, 1) for dx in (-1, 0, 1))
                    amount.append(value - edges * GOOP_EDGE & 0xFF)
                else:
                    amount.append(0)
        layers.append({"kind": GOOP_KINDS[kind], "min": scaled([left, base, top]), "max": scaled([right, bottom]),
                       "cell": cell * SCALE, "width": width, "height": height, "depth": runs(depth), "amount": runs(amount)})
    return layers


# Climbed as a pole as wide and high as the last two figures of MapObjInit.cpp's hit data, in units; then the leaves'
# touch and pound impulses, stiffness and damping (TMapObjTree::initEach), and the radius and height within which the tree
# hears of him.
TREES = {"palmNormal": (80, 950, 12, 0.001, 0.006, 0.01, 0.97, 600, 1400),
         "palmLeaf": (0, 0, 12, 0.001, 0.006, 0.01, 0.97, 600, 300),
         "palmOugi": (80, 950, 8, 0.001, 0.006, 0.01, 0.97, 530, 1200),
         "palmSago": (80, 950, 12, 0.001, 0.006, 0.01, 0.97, 750, 1600),
         "palmNatume": (80, 950, 8, 0.001, 0.006, 0.01, 0.97, 530, 1400),
         "BananaTree": (80, 700, 8, 0.004, 0.008, 0.03, 0.9, 700, 1600)}


def joint_places(model):
    """Each joint's rotation matrix, place and scale in its model at rest."""
    from calibrate_motion import section, skeleton
    joint = section(model, b"JNT1")
    (start, table) = struct.unpack_from(">2I", joint, 12)
    found = {}
    for index, parent in skeleton(model)[1]:
        entry = start + 64 * struct.unpack_from(">H", joint, table + 2 * index)[0]
        size, place = struct.unpack_from(">3f", joint, entry + 4), struct.unpack_from(">3f", joint, entry + 24)
        turn = game_matrix([v * 180 / 32768 for v in struct.unpack_from(">3h", joint, entry + 16)])
        if parent is not None:
            over, base, grown = found[parent]
            place = [base[i] + sum(over[i][k] * grown[k] * place[k] for k in range(3)) for i in range(3)]
            turn, size = _product(over, turn), [a * b for a, b in zip(grown, size)]
        found[index] = (turn, list(place), list(size))
    return found


def tree_leaves(obj, files):
    """The leaves of a `TMapObjTree`, which swing about their joints' X axes under his feet."""
    _, _, count, touch, pound, stiffness, damping, reach, tall = TREES[obj["key"]]
    joints = joint_places(files[f"mapobj/{obj['key'].lower()}.bmd"])
    whole, meshes = game_matrix(obj["rotation"]), []
    for leaf in range(count):
        path = f"mapobj/{obj['key'].lower().removesuffix('leaf')}leaf{leaf + 1:02d}.col"
        vertices, triangles, surfaces, _ = parse_col(files[path], values=True)
        turn, place, size = joints[count - leaf]
        size = [a * b for a, b in zip(size, obj["scale"])]
        at = [obj["position"][i] + sum(whole[i][k] * obj["scale"][k] * place[k] for k in range(3)) for i in range(3)]
        turn = _product(whole, turn)
        meshes.append({"id": f"{obj['id']}_leaf{leaf + 1:02d}", "vertices": [[a * b for a, b in zip(v, size)] for v in vertices],
                       "triangles": triangles, "surfaces": surfaces, "position": scaled(at),
                       "rotation": native_angles(None, turn),
                       "motion": {"kind": "rotate", "axis": [1.0, 0.0, 0.0], "speed": 0.0, "sun_part": {
                           "part": "leaf", "touch": touch, "pound": pound, "stiffness": stiffness, "damping": damping,
                           "foot": scaled(obj["position"]), "reach": reach * SCALE * max(obj["scale"][0], obj["scale"][2]),
                           "height": tall * SCALE * obj["scale"][1]}},
                       "source": {"class": obj["type"], "name": obj["name"], "collision_file": path, "offset": obj["offset"],
                                  "reference": "doldecomp/sms src/MoveBG/MapObjTree.cpp"}})
    return meshes


def fence_roll(files):
    """A lying panel's turn about its own Y axis and its slide along Z after each update of its roll. The actor plays
    `fence_revolve_inner_roll_down.bck`, a frame every two updates; the one for the way back holds the same keys."""
    from calibrate_motion import sample, tracks
    frames, joints, unit = tracks(files["mapobj/fence_revolve_inner_roll_down.bck"], 1)
    return [[sample(joints[0][4], k / 2) * unit, sample(joints[0][8], k / 2) * SCALE] for k in range(2 * frames)]


def fence_rail(obj, rails):
    """What `TRailFence` does once it is struck, from the node next to it to the one that ends its rail (0x8)."""
    nodes = rails.get(rail_name(obj) or "")
    if not nodes:
        return None
    at = min(range(len(nodes)), key=lambda i: math.dist(nodes[i]["position"], obj["position"]))
    path, before = [at], None
    while not nodes[at]["flags"] & 8 and len(path) <= len(nodes):
        ahead = [i for i in nodes[at]["connections"] if i != before]
        if not ahead:
            break
        before, at = at, min(ahead, key=lambda i: math.dist(nodes[i]["position"], nodes[at]["position"]))
        path.append(at)
    placed = game_matrix(obj["rotation"])
    away = [[(a - b) * SCALE for a, b in zip(place, obj["position"])]
            for place in [[0.0, 0.0, 0.0]] + [nodes[i]["position"] for i in path]]
    origin, *path = [[sum(placed[k][i] * v[k] for k in range(3)) for i in range(3)] for v in away]
    return {"part": "rail", "path": path, "origin": origin,
            "step": 8.0 * SCALE, "wait": 240, "gravity": 0.3 * SCALE, "depth": 50000.0 * SCALE}


def fences(obj, files, rails):
    """The collision of `TFence`, `TRevolvingFenceOuter` and `TRevolvingFenceInner`, which choose their files by how the
    actor stands. One that turns is a frame that stays and a panel (MapObjFence.cpp)."""
    stands = abs(obj["rotation"][0]) < 1.0 and abs(obj["rotation"][2]) < 1.0
    way = "v" if stands else "h"
    if obj["type"] == "Fence":
        if obj["key"] == "fence3x3":
            parts = [("fence", f"fence_half_{way}", None)]
        else:
            parts = [("fence", "fence_normal_v" if stands else "fence_h", None)]
    elif obj["type"].startswith("FenceWater"):
        lies = obj["type"] == "FenceWaterH"
        water = {"part": "water", "lies": lies, "turn": 2.1, "back": 3.0, "wait": 600,
                 "target": [0.0 if lies else 5.0, -1.5, 0.0], "reach": 1.0, "height": 3.0}
        parts = ([("fence", "fencewaterh", {**water, "solid": "rests"}), ("floor", "fencewaterh_ground", {**water, "solid": "moves"})]
                 if lies else [("fence", "fencewaterv", water)])
    elif obj["type"] == "RailFence":
        parts = [("fence", "fence_normal_v", fence_rail(obj, rails))]
    else:
        motion = ({"part": "panel", "step": 4.0} if stands else {"part": "hatch", "roll": fence_roll(files)})
        parts = [("frame", f"fence_revolve_outer_{way}", None)] if obj["type"] == "FenceRevolve" else []
        parts.append(("panel", f"fence_revolve_inner_{way}", motion))
    meshes = []
    for name, file, motion in parts:
        path = f"mapobj/{file}{'' if 'water' in file else '_tool'}.col"
        vertices, triangles, surfaces, _ = parse_col(files[path], values=True)
        vertices = [[a * b for a, b in zip(vertex, obj["scale"])] for vertex in vertices]
        mesh = {"id": f"{obj['id']}_{name}", "vertices": vertices, "triangles": triangles, "surfaces": surfaces,
                "position": scaled(obj["position"]), "rotation": native_rotation(obj["rotation"]),
                "source": {"class": obj["type"], "name": obj["name"], "collision_file": path, "offset": obj["offset"]}}
        if motion:
            mesh["motion"] = {"kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": 0.0, "sun_part": motion}
        meshes.append(mesh)
    return meshes


def npc_thrower(obj):
    """A Pianta whose TNpcThrow flag is set, or None.

    TBaseNPC::setIndividualDifference_ reads, after the name and graph strings,
    six colour words, two flags, the action word, throw speed, throw angle and
    one more word. TNpcThrow exists when action bit 0 is set. TNpcThrow::throwMario
    launches along (0, sin a, -cos a) turned by the actor yaw. Talk limits and the
    start frame are npc/npcnormal.prm's mSLThrowTalkAccept* and mSLThrowStartFrame.
    """
    if not obj["type"].startswith("NPCMonte"):
        return None
    data, cursor = obj["rest"], 4
    for _ in range(2):
        if cursor + 2 > len(data):
            return None
        length, = struct.unpack_from(">H", data, cursor)
        cursor += 2 + length
    if cursor + 48 > len(data):
        return None
    words = struct.unpack_from(">12i", data, cursor)
    action, speed, angle = words[8], words[9], words[10]
    if action < 0 or not action & 1 or speed <= 0:
        return None
    # setMonteActionFlag_ indexes this table with the second flag word.
    index = words[7] if 0 <= words[7] < len(MONTE_ACTION_FLAGS) else 0
    flags = MONTE_ACTION_FLAGS[index]
    turns = obj["type"] not in ("NPCMonteMF", "NPCMonteMG") and not flags & 0x0C01
    elevation = math.radians(min(90, max(0, angle)))
    yaw = math.radians(obj["rotation"][1])
    horizontal = math.cos(elevation)
    metres = speed * sms_params.UNITS_TO_M_S
    return {"id": obj["id"], "position": scaled(obj["position"]),
            "velocity": [-horizontal * math.sin(yaw) * metres, math.sin(elevation) * metres,
                         -horizontal * math.cos(yaw) * metres],
            "accept_distance": THROW_TALK_DISTANCE * SCALE, "accept_height": THROW_TALK_HEIGHT * SCALE,
            "delay_seconds": THROW_START_FRAME / CONTROL_HZ, "turns_to_player": turns,
            "source": {"class": obj["type"], "offset": obj["offset"], "throw_speed_raw": speed,
                       "throw_angle_degrees": angle, "reference": "doldecomp/sms src/NPC/NpcThrow.cpp",
                       "notice": "The action button stands in for the conversation; the dialog, its accept angle and refusal are not simulated. The arc starts at the actor."}}


def nozzle_item(obj):
    """The item key of a NozzleBox (for example `rocket_nozzle_item`): a length-prefixed string after the model key."""
    rest = obj["after_key"]
    if len(rest) >= 2:
        (length,) = struct.unpack_from(">H", rest, 0)
        if 0 < length <= 40 and 2 + length <= len(rest):
            return rest[2:2 + length].decode("ascii", "replace")
    return None


def fludd_for(by_type):
    """Read Mario's initial flag; old synthetic fragments use an explicit fallback."""
    mario = by_type.get("Mario", [None])[0]
    equipment = sms_equipment.mario_flags(mario) if mario else None
    if equipment is not None:
        if not equipment["has_fludd"]:
            return None, "TMario::load disables FLUDD: serialized equipment flag bit 0 is set."
        return {"nozzle": "hover", "switchable": True, "start_with_spray": True}, (
            "TMario::load enables FLUDD: serialized equipment flag bit 0 is clear. "
            "The primary-Shine save flag removes it on first visits to theft stages; return visits retain it. "
            "Fresh equipment uses spray/hover; saved secondary-nozzle unlocks are not simulated."
        )
    present = sorted(t for t in by_type if t in FLUDD_OBJECTS)
    if not present:
        return None, "no FLUDD-only object in the scene: Mario has no FLUDD here"
    return {"nozzle": "hover", "switchable": True, "start_with_spray": True}, (
        f"FLUDD inferred from {present}; authored fresh-start equipment is spray/hover. "
        "Placed nozzle boxes unlock rocket/turbo through a descending stomp; save-file unlocks are not simulated."
    )


def euler_radians(degrees):
    return [math.radians(v) for v in degrees]


def _axis_rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    i, j = ((1, 2), (2, 0), (0, 1))[axis]
    matrix = [[float(a == b) for b in range(3)] for a in range(3)]
    matrix[i][i] = matrix[j][j] = c
    matrix[i][j], matrix[j][i] = -s, s
    return matrix


def _product(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def game_matrix(degrees):
    """MsMtxSetTRS / MsMtxSetXYZRPH rotation: Rz(z) * Ry(y) * Rx(x)."""
    x, y, z = euler_radians(degrees)
    return _product(_axis_rotation(2, z), _product(_axis_rotation(1, y), _axis_rotation(0, x)))


def native_rotation(degrees):
    """Native Rx*Ry*Rz radians giving the game's rotation.

    Angles are kept verbatim whenever both orders already agree.
    """
    return native_angles(euler_radians(degrees), game_matrix(degrees))


def native_angles(plain, wanted):
    """Native Rx*Ry*Rz radians of the rotation `wanted`: `plain` if that already gives it."""
    if plain is not None:
        native = _product(_axis_rotation(0, plain[0]),
                          _product(_axis_rotation(1, plain[1]), _axis_rotation(2, plain[2])))
        if all(abs(wanted[i][j] - native[i][j]) < 1e-9 for i in range(3) for j in range(3)):
            return plain
    sine = max(-1.0, min(1.0, wanted[0][2]))
    if abs(sine) > 1.0 - 1e-9:
        return [math.atan2(wanted[2][1], wanted[1][1]), math.copysign(math.pi / 2, sine), 0.0]
    return [math.atan2(-wanted[1][2], wanted[2][2]), math.asin(sine),
            math.atan2(-wanted[0][1], wanted[0][0])]


def scaled(values):
    return [v * SCALE for v in values]


def world_vertices(mesh):
    """All placed vertices, using the native mesh's Rx * Ry * Rz rotation."""
    rx, ry, rz = mesh["rotation"]
    sx, cx, sy, cy, sz, cz = math.sin(rx), math.cos(rx), math.sin(ry), math.cos(ry), math.sin(rz), math.cos(rz)
    px, py, pz = mesh["position"]
    for x, y, z in mesh["vertices"]:
        x, y = cz * x - sz * y, sz * x + cz * y
        x, z = cy * x + sy * z, -sy * x + cy * z
        y, z = cx * y - sx * z, sx * y + cx * z
        yield [px + x, py + y, pz + z]


def classify_shine(name):
    if "赤コイン" in name:
        return "red_coins"
    if "１００" in name or "100" in name:
        return "hundred_coins"
    return "main"


# Positive raw values are multiplied by ten, then divided by 120 for the HUD.
# The retained raw-units alias applies to positive values; zero uses the source
# default. See sms_timing for the primary-source chain and quantization.
TIMER_UNITS_PER_SECOND = sms_timing.HUD_TIMER_UNITS_PER_SECOND // sms_timing.RED_COIN_RAW_MULTIPLIER


def timer_steps(raw):
    return sms_timing.red_coin_timing(raw, CONTROL_HZ)["lifetime_steps"]


def timer_frames(obj):
    """Legacy name: return the raw scene u32, not a number of frames."""
    data = obj["after_key"]
    if len(data) >= 4:
        (value,) = struct.unpack_from(">I", data, 0)
        return value
    return 0


def build_level(scene_name, szs_bytes, source_info, *, extra_actors=False, main_course=False, expanded_actors=False,
                game_body=False, goop_stamps=None):
    if expanded_actors:
        from enemy_ai_catalog import SUNSHINE_ACTORS, reference_enemy
        extra_actors = True
    files = rarc_files(decompress(szs_bytes))
    if "map/map.col" not in files or "map/scene.bin" not in files:
        raise ImportFailure(f"{scene_name}: archive has no map/map.col or map/scene.bin")
    report = {"scene": scene_name, "skipped_collision_types": {}, "unmapped_actor_counts": {}, "warnings": [],
              "original_runtime_ported": False}
    # The game's own Mario comes with everything that moves updating 120 times a second.
    actor_hz = 120 if game_body else CONTROL_HZ
    breath = cloud_breath(files) if game_body else []
    water_triangles = []
    vertices, triangles, surfaces, skipped = parse_col(files["map/map.col"], water=water_triangles, values=game_body)
    for key, count in skipped.items():
        report["skipped_collision_types"][key] = report["skipped_collision_types"].get(key, 0) + count
    meshes = [{"id": f"{scene_name}_map", "vertices": vertices, "triangles": triangles, "surfaces": surfaces,
               "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "source": {"file": "map/map.col"}}]
    scene = files["map/scene.bin"]
    nodes = scan_nodes(scene)
    report["non_actor_node_counts"] = {
        kind: sum(node["type"] == kind for node in nodes)
        for kind in sorted(CONTAINER_TYPES)
        if any(node["type"] == kind for node in nodes)
    }
    objects = [o for o in (decode_object(n) for n in nodes) if o]
    by_type = {}
    for obj in objects:
        by_type.setdefault(obj["type"], []).append(obj)

    mario = by_type.get("Mario", [None])[0]
    if mario is None:
        raise ImportFailure(f"{scene_name}: no Mario start object")
    position = scaled(mario["position"])
    spawn = {"position": [position[0], position[1] + BODY_OFFSET, position[2]], "yaw": math.radians(mario["rotation"][1])}

    collectibles, switches, breakables = [], [], []
    for obj in by_type.get("NozzleBox", []):
        item = nozzle_item(obj)
        if item not in NOZZLE_ITEMS:
            report["warnings"].append(f"{obj['id']}: unsupported nozzle item {item!r}")
            continue
        p = scaled(obj["position"])
        size = [2.0 * abs(v) for v in obj["scale"]]
        breakables.append({"id": obj["id"], "kind": "box", "attack": "stomp",
                           "position": [p[0], p[1] + size[1] / 2, p[2]], "size": size,
                           "source": {"class": "NozzleBox", "item": item, "offset": obj["offset"],
                                      "notice": "Box approximation of the original radius-100/height-200 receive sensor; no solid collision. Item throw, box regeneration and save-file unlocks are not ported."}})
        collectibles.append({"id": obj["id"] + "_item", "kind": "nozzle_" + NOZZLE_ITEMS[item],
                             "position": [p[0], p[1] + 0.5, p[2]], "radius": 0.6,
                             "spawn": {"trigger": "breakable", "source": obj["id"], "at": "authored"}})
    for obj in by_type.get("WaterHitHideObj", []):
        if len(obj["after_key"]) < 4:
            continue
        event, = struct.unpack_from(">I", obj["after_key"])
        # MapObjBaseManager's event factory explicitly maps these to 1-ups.
        # Other events need their own source contract; never invent a Shine.
        if event not in (2000, 2001):
            report["warnings"].append(f"{obj['id']}: hidden event {event} is not mapped")
            continue
        p = scaled(obj["position"])
        breakables.append({"id": obj["id"], "kind": "box", "attack": "water",
                           "position": [p[0], p[1] + 0.1, p[2]], "size": [1.2, 0.2, 1.2],
                           "source": {"class": "WaterHitHideObj", "event_id": event,
                                      "notice": "Box approximation of the radius-60/height-20 water receive sensor; revealed-item throw is not simulated."}})
        collectibles.append({"id": obj["id"] + "_item", "kind": "one_up",
                             "position": [p[0], p[1] + 0.5, p[2]], "radius": 0.5,
                             "spawn": {"trigger": "breakable", "source": obj["id"], "at": "authored"}})
    for obj in by_type.get("RedCoinSwitch", []):
        frames = timer_frames(obj)
        timing = sms_timing.red_coin_timing(frames, CONTROL_HZ)
        p = scaled(obj["position"])
        switches.append({"id": f"redcoinswitch_{obj['offset']}", "kind": "ground_pound", "position": [p[0], p[1] + 0.3, p[2]],
                         "radius": 0.9, "source": {"class": "RedCoinSwitch", "timer_raw": frames,
                                                   "timer_seconds": timing["seconds"],
                                                   "timer_internal_units": timing["internal_units"],
                                                   "timer_defaulted": timing["defaulted"],
                                                   "timer_rules": sms_timing.RED_COIN_SOURCES,
                                                   "notice": "Reference trigger region. Nominal duration follows TRedCoinSwitch::load (positive raw x10, otherwise 1200) and EventWatcher's HUD conversion /120. Native lifetime rounds upward to a control boundary. Original switch animation/event delays and pickup-immunity timing are not reproduced."}})
    switch = switches[0] if switches else None
    if len(switches) > 1:
        report["warnings"].append("several RedCoinSwitch objects: red coins are linked to the first one")
    lifetime = (timer_steps(switch["source"]["timer_raw"]) if switch else 0)
    for obj in by_type.get("Coin", []):
        p = scaled(obj["position"])
        collectibles.append({"id": obj["id"], "kind": "coin", "position": p, "radius": 0.5, "value": 1,
                             "source": {"class": "Coin", "offset": obj["offset"]}})
    reds = []
    for obj in by_type.get("CoinRed", []):
        p = scaled(obj["position"])
        item = {"id": obj["id"], "kind": "red_coin", "position": p, "radius": 0.5, "value": RED_COIN_VALUE,
                "source": {"class": "CoinRed", "offset": obj["offset"]}}
        if switch:
            item["spawn"] = {"trigger": "switch", "source": switch["id"], "at": "authored"}
            if lifetime:
                item["spawn"]["lifetime_steps"] = lifetime
        collectibles.append(item)
        reds.append(item)
    for obj in by_type.get("CoinBlue", []):
        p = scaled(obj["position"])
        collectibles.append({"id": obj["id"], "kind": "blue_coin", "position": p, "radius": 0.5, "value": 1,
                             "source": {"class": "CoinBlue", "offset": obj["offset"], "notice": BLUE_COIN_NOTE}})

    yellow_value = sum(c["value"] for c in collectibles if c["kind"] in ("coin", "red_coin"))
    variants, shines = [], []
    for obj in by_type.get("Shine", []):
        role = classify_shine(obj["name"])
        p = scaled(obj["position"])
        shine = {"id": obj["id"], "kind": "star", "position": p, "radius": 0.9, "value": 1,
                 "source": {"class": "Shine", "name": obj["name"], "role": role, "offset": obj["offset"]}}
        if role == "red_coins":
            if len(reds) < RED_COINS_FOR_SHINE:
                report["warnings"].append(f"{obj['id']}: red-coin Shine omitted; this scene places only {len(reds)} of {RED_COINS_FOR_SHINE} red coins")
                continue
            shine["requires"] = {"red_coins": RED_COINS_FOR_SHINE}
            shine["spawn"] = {"trigger": "requirements", "at": "authored"}
        elif role == "hundred_coins":
            if yellow_value < HUNDRED_COINS:
                report["warnings"].append(f"{obj['id']}: 100-coin Shine omitted; this scene offers only {yellow_value} coins")
                continue
            shine["requires"] = {"coins": HUNDRED_COINS}
            shine["spawn"] = {"trigger": "requirements", "at": "authored"}
        shines.append((role, shine))
    used = {}
    for role, shine in shines:
        used[role] = used.get(role, 0) + 1
        variant_id = role if used[role] == 1 else f"{role}_{used[role]}"
        shine["variants"] = [variant_id]
        variants.append({"id": variant_id, "name": {"main": "Main Shine", "red_coins": "Red Coin Shine",
                                                    "hundred_coins": "100-Coin Shine"}[role] + ("" if used[role] == 1 else f" ({used[role]})"),
                         "goal_star": shine["id"], "spawn": spawn})
        collectibles.append(shine)
    if not variants:
        variants.append({"id": "collect", "name": "Coin collection (no Shine placed in this scene)", "spawn": spawn})
        report["warnings"].append("no Shine object in scene.bin; this imported collection variant has no completion objective")

    # Static objects that carry their own collision file.
    handled = {"Mario", "Coin", "CoinRed", "CoinBlue", "Shine", "RedCoinSwitch", "NozzleBox"}
    handled_ids = {b["id"] for b in breakables}
    placed = 0
    enemies = []
    poles = []
    throwers = []
    rails = parse_rails(files["map/scene.ral"]) if "map/scene.ral" in files else {}
    for obj in objects:
        if obj["type"] in handled or obj["id"] in handled_ids or not (obj["key"] or obj["type"]):
            continue
        if obj["type"] in FRUIT_BOAT_MANAGERS:
            continue
        if obj["type"] in FRUIT_BOATS:
            stage = next((c["stage"] for c in source_info.get("stage_contexts", [])), None)
            boat = fruit_boat(obj, files, stage)
            if boat:
                meshes.append(boat)
                placed += 1
                report["fruit_boat_actors"] = report.get("fruit_boat_actors", 0) + 1
                continue
        pole = pole_actor(obj)
        if pole:
            poles.append(pole)
            continue
        if game_body and obj["type"] in TREE_OBJECTS and obj["key"] in TREES:
            wide, tall = (v * s * SCALE for v, s in zip(TREES[obj["key"]], (obj["scale"][0], obj["scale"][1])))
            if wide:
                poles.append({"id": obj["id"], "position": scaled(obj["position"]), "height": tall, "radius": wide})
            leaves = tree_leaves(obj, files)
            meshes.extend(leaves)
            report["tree_leaves"] = report.get("tree_leaves", 0) + len(leaves)
        thrower = npc_thrower(obj)
        if thrower:
            throwers.append(thrower)
            continue
        candidates = []
        for stem in (obj["key"], obj["type"]):
            if stem:
                for name in MAPOBJ_COLLISIONS.get(stem.lower(), []) + [stem.lower()]:
                    candidates += [f"mapobj/{name}.col", f"{name}.col"]
        path = next((c for c in candidates if c in files), None)
        if path is None and obj["type"] in ENEMY_TYPES:
            if extra_actors:
                winged = obj["type"] != "HamuKuri"
                enemies.append({"id": obj["id"], "kind": "sms_hamukuri",
                                "position": scaled(obj["position"]),
                                "radius": 0.55, "patrol": [], "speed": 0, "health": 1,
                                "sms_hamukuri": {"yaw": math.radians(obj["rotation"][1]), "unit_scale": SCALE, "winged": winged},
                                "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                           "reference": "doldecomp/sms src/Enemy/hamukuri.cpp",
                                           "notice": "30 Hz THamuKuri/THaneHamuKuri patrol, 8 m chase, FLUDD Jitabata flip (200 frames) and stomp defeat; animations, coin drops and graph paths are not ported."}})
            else:
                enemies.append({"id": obj["id"], "kind": "goomba", "position": [v + (0.55 if i == 1 else 0.0) for i, v in enumerate(scaled(obj["position"]))],
                                "radius": 0.55, "patrol": [], "speed": 0, "health": 1,
                                "source": {"class": obj["type"], "offset": obj["offset"], "classification": "simplified_marker",
                                           "notice": "A stationary stompable marker with a reference water stun; the Strollin' Stu's walk, chase and original FLUDD reactions are not ported."}})
            continue
        if path is None and extra_actors and obj["type"] == "HamukuriLauncher":
            enemies.append({"id": obj["id"], "kind": "sms_hamukuri_launcher",
                            "position": scaled(obj["position"]),
                            "radius": 1.0, "patrol": [], "speed": 0, "health": 5,
                            "sms_launcher": {"rotation": [math.radians(a) for a in obj["rotation"]], "unit_scale": SCALE, "launch_period": 180, "max_active": 3},
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                       "reference": "doldecomp/sms src/Enemy/launcher.cpp and src/Enemy/hamukuri.cpp",
                                       "notice": "30 Hz THamuKuriLauncher periodic Strollin' Stu spawning (180 frames, up to 3 active) and 5-hit FLUDD water destruction; animations and HP regen are not ported."}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and extra_actors and obj["type"] == "SamboHead":
            enemies.append({"id": obj["id"], "kind": "sms_sambo_head",
                            "position": scaled(obj["position"]),
                            "radius": 0.65, "patrol": [], "speed": 0, "health": 1,
                            "sms_sambo_head": {"yaw": math.radians(obj["rotation"][1]), "unit_scale": SCALE},
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                       "reference": "doldecomp/sms src/Enemy/hanasambo.cpp",
                                       "notice": "30 Hz TSamboHead hide/appear (8 m / 10 m), hop attack (20-frame prepare), FLUDD knockback and wall-crash defeat; flower coin bloom and animations are not ported."}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and extra_actors and obj["type"] in ("TobiPukuLaunchPad", "MoePukuLaunchPad"):
            fiery = obj["type"] == "MoePukuLaunchPad"
            enemies.append({"id": obj["id"], "kind": "sms_tobi_puku_pad",
                            "position": scaled(obj["position"]),
                            "radius": 0.9, "patrol": [], "speed": 0, "health": 1,
                            "sms_tobi_puku_pad": {"yaw": math.radians(obj["rotation"][1]), "unit_scale": SCALE, "launch_interval": 300, "fiery": fiery},
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                       "reference": "doldecomp/sms src/Enemy/tobiPuku.cpp",
                                       "notice": "30 Hz TTobiPukuLaunchPad periodic Cheep-Cheep launch (300 frames, gravity 0.2, 3 bounces at 0.8x, 200-frame life) and FLUDD defeat."}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and extra_actors and obj["type"] == "TabePuku":
            enemies.append({"id": obj["id"], "kind": "sms_tabe_puku",
                            "position": scaled(obj["position"]),
                            "radius": 1.3, "patrol": [], "speed": 0, "health": 1,
                            "sms_tabe_puku": {"yaw": math.radians(obj["rotation"][1]), "unit_scale": SCALE},
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                       "reference": "doldecomp/sms src/Enemy/TabePuku.cpp",
                                       "notice": "30 Hz TTabePuku territory chase (10 m range, 0.95 water friction, 1.3 m radius); bite-drag animation and graph wander are approximated."}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and extra_actors and obj["type"] == "HanaSambo":
            enemies.append({"id": obj["id"], "kind": "sms_hana_sambo",
                            "position": scaled(obj["position"]),
                            "radius": 0.8, "patrol": [], "speed": 0, "health": 1,
                            "sms_hana_sambo": {"yaw": math.radians(obj["rotation"][1]), "unit_scale": SCALE},
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "source_adapter",
                                       "reference": "doldecomp/sms src/Enemy/hanasambo.cpp",
                                       "notice": "30 Hz THanaSambo hide/appear (8 m / 10 m), 2 m lunge attack (30 frames / 200-frame interval), FLUDD freeze and stomp defeat."}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and expanded_actors and obj["type"] in SUNSHINE_ACTORS:
            cls = obj["type"]
            boss = "Boss" in cls
            radius = 1.3 if boss else 0.7 if cls == "Yumbo" else 0.55
            x, y, z = scaled(obj["position"])
            enemies.append(reference_enemy(obj["id"], [x,y+radius,z], SUNSHINE_ACTORS[cls],
                            {"class": cls, "offset": obj["offset"]}, radius=radius,boss=boss))
            report["expanded_enemies"] = report.get("expanded_enemies", 0) + 1
            continue
        if path is None and extra_actors and obj["type"] in EXTRA_ENEMY_TYPES:
            kind, radius, hp, notice = EXTRA_ENEMY_TYPES[obj["type"]]
            enemies.append({"id": obj["id"], "kind": kind, "position": [v + (radius if i == 1 else 0.0) for i, v in enumerate(scaled(obj["position"]))],
                            "radius": radius, "patrol": [], "speed": 0, "health": hp,
                            "source": {"class": obj["type"], "offset": obj["offset"], "classification": "reference_adapter",
                                       "notice": notice}})
            report["extra_actor_enemies"] = report.get("extra_actor_enemies", 0) + 1
            continue
        if path is None and obj["type"] in ONE_UP_TYPES:
            collectibles.append({"id": obj["id"], "kind": "one_up", "position": scaled(obj["position"]), "radius": 0.5, "value": 1,
                                 "source": {"class": obj["type"], "offset": obj["offset"]}})
            continue
        if game_body and obj["type"] in FENCE_OBJECTS:
            made = fences(obj, files, rails)
            meshes.extend(made)
            placed += 1
            report["fences"] = report.get("fences", 0) + 1
            report["turning_fences"] = report.get("turning_fences", 0) + sum("motion" in mesh for mesh in made)
            continue
        if path is None:
            report["unmapped_actor_counts"][obj["type"]] = report["unmapped_actor_counts"].get(obj["type"], 0) + 1
            continue
        v, t, s, sk = parse_col(files[path], values=game_body)
        if not t:
            continue
        sx, sy, sz = obj["scale"]
        v = [[a * sx, b * sy, c * sz] for a, b, c in v]
        if sx * sy * sz < 0:
            t = [[a, c, b] for a, b, c in t]
        mesh = {"id": f"{obj['id']}_collision", "vertices": v, "triangles": t, "surfaces": s,
                "position": scaled(obj["position"]),
                # The TRailBlock adapter reads the authored angles as RPH itself.
                "rotation": (euler_radians if obj["type"] in RAIL_BLOCK_OBJECTS and rail_name(obj) in rails
                             else native_rotation)(obj["rotation"]),
                "source": {"class": obj["type"], "name": obj["name"], "collision_file": path, "offset": obj["offset"]}}
        if obj["type"] in ROLL_OBJECTS:
            try:
                mesh["motion"], raw_speed = roll_motion(obj, actor_hz)
                mesh["source"]["roll"] = {"angular_speed_raw": raw_speed, "actor_hz": actor_hz,
                    "reference": "doldecomp/sms src/MoveBG/MapObjRailBlock.cpp TRollBlock",
                    "notice": "Serialized local-Z rotation at actor_hz updates a second; native continuous interpolation. Original animation/culling and the shared base transform calibration remain unvalidated."}
                report["rotating_blocks"] = report.get("rotating_blocks", 0) + 1
            except ImportFailure as exc:
                report["warnings"].append(str(exc))
        if extra_actors and obj["type"] == "MapObjFloatOnSea":
            stage = next((c["stage"] for c in source_info.get("stage_contexts", [])), None)
            amp_x, amp_z = WAVE_AMPLITUDES.get(stage, WAVE_AMPLITUDE_DEFAULT)
            key_lower = (obj["key"] or "").lower()
            lean_rate, restore_rate, max_tilt_rad, hw_x, hw_z, push_dip = FLOAT_ON_SEA_PARAMS.get(key_lower, FLOAT_ON_SEA_DEFAULT)
            mesh["motion"] = {
                "kind": "ping_pong",
                "axis": [0.0, 1.0, 0.0],
                "speed": 0.0,
                "amplitude": 0.0,
                "float_on_sea": {
                    "unit_scale": SCALE,
                    "wave_amplitude": [amp_x, amp_z],
                    "wave_phase": [0.0, 0.0],
                    "lean_rate": lean_rate,
                    "restore_rate": restore_rate,
                    "max_tilt_rad": max_tilt_rad,
                    "half_width_x": hw_x,
                    "half_width_z": hw_z,
                    "push_dip": push_dip,
                },
            }
            mesh["source"]["float_on_sea"] = {"stage": stage, "model_key": obj["key"], "wave_amplitude": [amp_x, amp_z],
                "reference": "doldecomp/sms src/MoveBG/MapObjFloat.cpp, MapObjBlock.cpp (TLeanBlock), MapObjWave.cpp",
                "notice": "30 Hz TLeanBlock weight tilting, TMapObjWave vertical wave height, and landing buoyancy dip from param_table; ripple particles and random initial wave phase are not ported."}
            report["float_on_sea_actors"] = report.get("float_on_sea_actors", 0) + 1
        if obj["type"] == "SandBlock":
            mesh["motion"] = sand_block_motion(abs(sy))
            mesh["source"]["sand_block"] = {"reference": "doldecomp/sms src/MoveBG/MapObjBlock.cpp TSandBlock",
                "notice": "Source wait, shrink, absence and restore timings per 30 Hz actor frame; the falling collision shrinks in height. Particles, sound, the restore animation and the sensor-limited collision registration are not ported."}
            report["sand_blocks"] = report.get("sand_blocks", 0) + 1
        if obj["type"] == "BrickBlock":
            # TBrickBlock::receiveMessage kills the actor on Mario's head attack.
            signal = "sms:brick:" + obj["id"]
            corners = list(world_vertices(mesh))
            low = [min(p[i] for p in corners) for i in range(3)]
            high = [max(p[i] for p in corners) for i in range(3)]
            breakables.append({"id": obj["id"], "kind": "box", "attack": "head_hit", "break_signal": signal,
                               "position": [(a + b) / 2 for a, b in zip(low, high)],
                               "size": [b - a for a, b in zip(low, high)],
                               "source": {"class": "TBrickBlock", "offset": obj["offset"],
                                          "reference": "doldecomp/sms src/MoveBG/MapObjBlock.cpp",
                                          "notice": "A rising underside hit removes the block and stops the ascent; the box is the collision bounds. The dropped item, particles, other attackers and respawn are not ported."}})
            mesh["block_signal"] = signal
            report["brick_blocks"] = report.get("brick_blocks", 0) + 1
        if obj["type"] == "TurboNozzleDoor":
            # MapObjDolpic.cpp removes collision only on SMS_IsMarioDashing().
            pair = re.fullmatch(r"空港ドア([ＡＢ])[０１]",obj["name"])
            signal = "sms:door:" + (pair.group(1) if pair else obj["id"])
            p = scaled(obj["position"])
            size = [2 * abs(sx),3 * abs(sy),2 * abs(sz)]
            breakables.append({"id":obj["id"],"kind":"box","attack":"turbo","break_signal":signal,
                               "position":[p[0],p[1]+size[1]/2,p[2]],"size":size,
                               "source":{"class":"TurboNozzleDoor","notice":"Reference box for the original radius-100/height-300 attack sensor. Turbo removes the mesh and collision; door animation/effects are not ported."}})
            mesh["block_signal"] = signal
            report["turbo_doors"] = report.get("turbo_doors",0)+1
        if obj["type"] == "RideCloud":
            cloud_rail = rail_name(obj)
            if cloud_rail in rails or cloud_rail is None and b"(null)" in obj["rest"]:
                mesh["motion"] = ride_cloud_motion(rails.get(cloud_rail), spline=bool(cloud_rail and cloud_rail.startswith("S_")), water_radius=3 * abs(sx))
                if breath:
                    mesh["motion"]["ride_cloud"]["breath"] = breath
                mesh["source"]["ride_cloud"] = {"rail": cloud_rail, "source": "doldecomp/sms src/MoveBG/MapObjCloud.cpp and src/Enemy/graph.cpp/spline.cpp",
                    "notice": "30 Hz source rail/cushion/growth states; S_ uses the natural cubic spline. A source-sized cylinder receives one event per unobstructed nominal spray ray, not the original particle manager. Culling, animations, source matrix/player calibration and complete water-particle behavior remain unverified."}
                report["ride_cloud_actors"] = report.get("ride_cloud_actors", 0) + 1
                if cloud_rail:
                    report["moving_ride_cloud_actors"] = report.get("moving_ride_cloud_actors", 0) + 1
                if cloud_rail and cloud_rail.startswith("S_"):
                    report["spline_ride_cloud_actors"] = report.get("spline_ride_cloud_actors", 0) + 1
            else:
                report["warnings"].append(f"RideCloud {obj['id']}: missing or undecoded graph; motion remains unsupported")
        if obj["type"] in WOOD_BLOCK_OBJECTS and rail_name(obj) in rails:
            motion = normal_lift_motion(rails[rail_name(obj)], spline=game_body and rail_name(obj).startswith("S_"))
            if motion:
                mesh["motion"] = motion
                mesh["source"]["rail"] = {"name": rail_name(obj), "nodes": len(rails[rail_name(obj)]),
                    "notice": "TWoodBlock inherits TNormalLift: destination mYaw speed, mPitch stops, rider flags and the 180-frame recycle. The recycle color fade, particles, culling and exact player status checks are not ported."}
                report["wood_block_lifts"] = report.get("wood_block_lifts", 0) + 1
                report["moving_lifts"] = report.get("moving_lifts", 0) + 1
        name = rail_name(obj) if obj["type"] in RAIL_OBJECTS else None
        if name and name in rails:
            motion = normal_lift_motion(rails[name], spline=game_body and name.startswith("S_")) if obj["type"] in NORMAL_LIFT_OBJECTS else rail_block_motion(rails[name])
            if motion:
                mesh["motion"] = motion
                mesh["source"]["rail"] = {"name": name, "nodes": len(rails[name]),
                                          "notice": "Linear NormalLift actor: destination mYaw speed, mPitch stops, rider flags and recycle/reset delay. Spline rails, culling, model animation and exact player status checks are not ported. Initial degree-two ties use stable shortest-distance selection." if obj["type"] in NORMAL_LIFT_OBJECTS else "Linear TRailBlock actor: destination mSpeed, compound RPH rotations, boarding flags and recycle. Spline/branch routing, culling, animation and original collision-on-contact filtering are not ported."}
                if obj["type"] in NORMAL_LIFT_OBJECTS:
                    report["normal_lift_actors"] = report.get("normal_lift_actors", 0) + 1
                else:
                    report["rail_block_actors"] = report.get("rail_block_actors", 0) + 1
                report["moving_lifts"] = report.get("moving_lifts", 0) + 1
        elif obj["type"] in RAIL_OBJECTS and name is None and b"(null)" in obj["rest"]:
            mesh["source"]["rail"] = {"name": None, "nodes": 0, "static_dummy_graph": True,
                "notice": "Serialized (null) graph: the source rail actor has no path to advance. Its authored collision remains static; model animation and contact/status details are not ported."}
            report["static_rail_actors"] = report.get("static_rail_actors", 0) + 1
        meshes.append(mesh)
        placed += 1
    report["objects_with_collision"] = placed
    if throwers:
        report["npc_throwers"] = len(throwers)
    if poles:
        report["climbable_poles"] = len(poles)
        report["warnings"].append("PoleNormal: source position, hit height and radius; climbing, sliding and the "
                                  "jump off reuse the simulator's reference pole controller, not TMario's pole states")
    report["unmapped_actor_counts"] = dict(sorted(report["unmapped_actor_counts"].items()))
    fludd, fludd_note = fludd_for(by_type)
    refills = [{"id": f"refill_{i:02d}", "position": scaled(o["position"]), "radius": REFILL_RADIUS_M,
                "source": {"class": "WaterRecoverObj", "offset": o["offset"]}}
               for i, o in enumerate(by_type.get("WaterRecoverObj", []))]
    report["fludd"] = fludd_note
    ported_roll_types = {m["source"]["class"] for m in meshes if m.get("source", {}).get("roll")}
    if report.get("ride_cloud_actors", 0) == len(by_type.get("RideCloud", [])):
        ported_roll_types.add("RideCloud")
    for actor_type in RAIL_OBJECTS:
        if sum(1 for m in meshes if m.get("source", {}).get("class") == actor_type and (
            m.get("motion", {}).get("normal_lift") or m.get("motion", {}).get("rail_block") or m["source"].get("rail", {}).get("static_dummy_graph")
        )) == len(by_type.get(actor_type, [])):
            ported_roll_types.add(actor_type)
    report["movement_not_ported"] = sorted(t for t in by_type if t not in ported_roll_types and re.search(r"Lift|Roll|Rail|Rotat|Cloud|Wave|Float|Move|Swing|Spin", t))

    points = [spawn["position"]] + [c["position"] for c in collectibles] + [m_["position"] for m_ in meshes[1:]]
    for mesh in meshes:
        points.extend(world_vertices(mesh))
        for node in mesh.get("motion", {}).get("normal_lift", {}).get("nodes", []):
            points.append(node["position"])
        for node in mesh.get("motion", {}).get("rail_block", {}).get("nodes", []):
            points.append(node["position"])
        cloud = mesh.get("motion", {}).get("ride_cloud")
        if cloud:
            points.extend(world_vertices({**mesh, "vertices": [[3*x,y,3*z] for x,y,z in mesh["vertices"]]}))
            radius = max(math.sqrt(x*x+y*y+z*z) for x,y,z in mesh["vertices"]) * 3 + .8
            for node in cloud.get("rail", {}).get("nodes", []):
                for sign in (-1,1):
                    points.append([value + sign * radius for value in node["position"]])
    bounds = {"min": [min(p[i] for p in points) - 30 for i in range(3)], "max": [max(p[i] for p in points) + 30 for i in range(3)]}
    prefix = re.split(r"(?:_ex|\d|[A-Z])", scene_name)[0]
    world = WORLDS.get(prefix, prefix)
    level_id = f"sunshine_{scene_name}_main" if main_course else f"sms_{scene_name}_original"
    if game_body:
        level_id = f"sms_{scene_name}_game"
    course_kind = "main course" if main_course else "secret course"
    document = {
        "schema_version": 1, "id": level_id, "name": f"Super Mario Sunshine {course_kind} {scene_name} ({world}, local disc import)",
        "description": "Original collision and placements with reference player/FLUDD behavior and water volumes. Selected source-based moving actors and interactions are simulated; the per-scene import report lists mapped and unsupported behavior. Original-game equivalence is unverified.",
        "physics_profile": "sunshine", "spawn": spawn, "bounds": bounds, "max_steps": 18000,
        "default_variant": variants[0]["id"], "variants": variants, "gravity": {"mode": "uniform", "vector": [0, -SUNSHINE_GRAVITY, 0]},
        "platforms": [], "meshes": meshes, "collectibles": collectibles, "enemies": enemies, "hazards": [], "breakables": breakables,
        "provenance": {"kind": "local_disc_import", "source_game": "Super Mario Sunshine", "scene": scene_name, "unit_scale": SCALE,
                       "original_collision_data": True, "exact_original_runtime": False, **source_info,
                       "notice": "Original locally read collision/placement data with simplified physics. See import_report."},
        "import_report": report,
    }
    if game_body:
        document["player_physics"] = {"sun_body": True}
    if fludd:
        document["fludd"] = {**fludd, "water_max": 100.0,
                             "nozzles": source_info.get("movement_parameters", {}).get("nozzle_settings", {})}
    if refills:
        document["refills"] = refills
    if switches:
        document["switches"] = switches
    equipment = sms_equipment.mario_flags(mario)
    contexts = source_info.get("stage_contexts", [])
    if equipment is not None and not contexts:
        report["warnings"].append("stageArc context absent: first-visit FLUDD theft cannot be resolved; serialized initial equipment is used")
    document["provenance"]["equipment"] = {"mario": equipment, "stage_contexts": contexts,
        "rules": [sms_equipment.SOURCE + "System/MarDirectorDirect.cpp", sms_equipment.SOURCE + "MoveBG/MapObjTown.cpp"],
        "notice": "Explicit first/return-visit mission states, not an emulation of the complete save manager."}
    sms_equipment.apply_visits(document, equipment, contexts)
    if poles:
        document["poles"] = poles
    if game_body and "map/tables.bin" in files:
        lines = wires(files["map/tables.bin"])
        if lines:
            document["wires"] = lines
            report["wires"] = len(lines)
    eggs = [decode_object(egg) for egg in scan_nodes(files["map/scene.bin"], {"EggYoshi"})] if game_body else []
    if eggs:
        # The game has one Yoshi. Here he is out of the first egg from the start: no fruit is carried to it.
        document["sun_yoshi"] = {"position": scaled(eggs[0]["position"]), "yaw": eggs[0]["rotation"][1]}
        report["yoshi_eggs"] = len(eggs)
    if game_body and goop_stamps:
        layers = goop_layers(files)
        if layers:
            document["goop"] = {"layers": layers, **goop_stamps}
            report["goop_layers"] = len(layers)
    if throwers:
        document["throwers"] = throwers
    if water_triangles:
        flat = [vertex for triangle in water_triangles for vertex in triangle]
        # thinkWaterSurface tests Mario against the water plane, not an
        # arbitrary distance below it. Extrude through the simulation bounds;
        # a fixed 40 m column incorrectly made Mare's deep chamber dry.
        depth = max(vertex[1] for vertex in flat) - bounds["min"][1]
        document["water"] = [{"id": f"{scene_name}_water", "vertices": flat, "depth": depth,
                              "triangles": [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(len(water_triangles))]}]
        report["water_triangles"] = len(water_triangles)
        report["water_depth_basis"] = "surface extrusion through the simulation lower bound; not an original water bottom"
        report["warnings"].append(f"water: {len(water_triangles)} surface triangles imported as swimmable water "
                                  f"({depth:.3f} m, through world bounds); the original air meter and drowning are not ported")
    return document


def write_atomic(path, payload, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise ImportFailure(f"Output exists: {path}; use --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Super Mario Sunshine ISO/GCM or RVZ")
    parser.add_argument("--scene", help="scene name such as dolpic_ex0")
    parser.add_argument("--all-secret", action="store_true", help="import every *_ex* scene")
    parser.add_argument("--main-courses", action="store_true", help="import the 9 main hub/course worlds (dolpic0, bianco0, ricco0, mamma0, pinnaBeach0, pinnaParco0, sirena0, mare0, monte0)")
    parser.add_argument("--expanded-actors", action="store_true", help="Use extra actors and decoded enemy placements with reference AI")
    parser.add_argument("--extra-actors", action="store_true", help="include opt-in reference adapters for MapObjFloatOnSea, HamukuriLauncher, SamboHead, Yumbo, TabePuku, and Puku launch pads")
    parser.add_argument("--source-sunshine-pole", action="store_true", help="enable TMario::barWait/barClimb pole climbing rules from doldecomp/sms MarioSpecial.cpp")
    parser.add_argument("--source-sunshine-swim", action="store_true", help="enable TMario::checkSwimJump/swimPaddleStart swim stroke rules from doldecomp/sms MarioSwim.cpp")
    parser.add_argument("--game-body", action="store_true", help="play as the Mario ported from the game (player_physics.sun_body), with objects that update 120 times a second; the levels are sms_SCENE_game")
    parser.add_argument("--output", type=Path, help="output file (with --scene)")
    parser.add_argument("--output-dir", type=Path, default=Path("levels"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        with Image(args.image) as image:
            fs = FileSystem(image)
            if not fs.game_id.startswith("GMS"):
                raise ImportFailure(f"not a Super Mario Sunshine image (game id {fs.game_id})")
            if args.all_secret:
                scenes = secret_scenes(fs)
            elif args.main_courses:
                scenes = list(MAIN_COURSE_SCENES)
            elif args.scene:
                scenes = [args.scene]
            else:
                scenes = []
            if not scenes:
                parser.error("pass --scene NAME, --all-secret, or --main-courses")
            try:
                params = sms_params.load_params(fs)
                movement = {"units_to_m_s": sms_params.UNITS_TO_M_S, "mismatches": sms_params.calibration_mismatches(params),
                            "parameters": sms_params.reference_parameters(params),
                            "nozzle_settings": sms_params.nozzle_settings(params),
                            "note": "The sunshine physics profile hard-codes the calibrated values of these tables (src/sim.rs SUN_*). "
                                    "units_to_m_s follows from 120 Mario updates per second, counted in the running game. Nozzle rates assume full pressure and successful nominal particle emission; emitter clipping and the original water manager are not ported. mismatches lists any constant that differs on this disc."}
            except (OSError, ValueError, KeyError) as exc:  # the parameter archive is optional context
                movement = {"error": str(exc)}
            stamps = None
            if args.game_body:
                common = rarc_files(decompress(fs.read("data/common.szs")))
                stamps = {name: goop_stamp(common[f"map/{name}.bti"]) for name in ("clean", "pollute")}
            archive_data = fs.read("data/stageArc.bin")
            contexts = sms_equipment.stage_archives(archive_data, scan_nodes)
            for name in scenes:
                path = f"data/scene/{name}.szs"
                data = fs.read(path)
                info = {"movement_parameters": movement, "source_image": {"game_id": fs.game_id, "region_file": args.image.name},
                        "stage_contexts": contexts.get(name, []), "stage_archive_sha256": hashlib.sha256(archive_data).hexdigest(),
                        "source_file": {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
                is_main = args.main_courses or ("_ex" not in name)
                document = build_level(name, data, info, extra_actors=args.extra_actors or args.main_courses, main_course=is_main, expanded_actors=args.expanded_actors, game_body=args.game_body, goop_stamps=stamps)
                if args.source_sunshine_pole:
                    document["sunshine_pole"] = True
                if args.source_sunshine_swim:
                    document["sunshine_swim"] = True
                target = args.output if args.output and not (args.all_secret or args.main_courses) else args.output_dir / f"{document['id']}.json"
                write_atomic(target, document, args.force)
                print(f"{target}: {len(document['meshes'])} meshes, {len(document['collectibles'])} collectibles, variants {[v['id'] for v in document['variants']]}")
    except (ImportFailure, ValueError, OSError) as exc:
        parser.exit(1, f"Sunshine import failed: {exc}\n")


if __name__ == "__main__":
    main()
