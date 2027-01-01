"""Read-only NitroFS + genuine SM64DS fixed-point KCL static collision import.

Independent format implementation. Primary references: SM64DSe-Ultimate
Documentation/kcl_format.txt and src/core/{formats/KCL.cs,NitroROM.cs}.
Never executes game code, patches the ROM, or overwrites it.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

from galaxy_formats import FormatError, _cross, _dot, _range, _unpack
from import_sm64 import write_atomic
import sm64ds_level_data as level_data
from ds_responses import add_measured_responses
import sm64ds_mechanisms as mechanisms
import sm64ds_thwomp as thwomp


TTC_PATH = "data/stage/clock_tower/clock_tower.kcl"
TTC_DIRECTORY = "data/stage/clock_tower/"
# Descriptor order (LVL_Overlay.h): model, collision, minimap tiles, minimap palette.
TTC_DESCRIPTOR_FILES = [TTC_DIRECTORY + name for name in
                        ("clock_tower_all.bmd", "clock_tower.kcl", "clock_tower_icg.bin", "clock_tower_icl.bin")]
FORMAT_REFERENCES = [
    "https://github.com/Gota7/SM64DSe-Ultimate/blob/master/Documentation/kcl_format.txt",
    "https://github.com/Gota7/SM64DSe-Ultimate/blob/master/src/core/formats/KCL.cs",
    "https://github.com/Gota7/SM64DSe-Ultimate/blob/master/src/core/NitroROM.cs",
]

STAR_SWITCH_TIMING_SOURCE = {
    "commit": "f7995e8211742ddb706266241a373e661ad4ada5",
    "path": "src/game/actors/d_a_obj_switch.cpp",
    "git_blob": "ee1df1be76c5b82afcfab066d66137c750007271",
}


def star_switch_frames(raw):
    """InitResources: 0/255 become 400 frames; other high bytes multiply by 10."""
    if type(raw) is not int or not 0 <= raw <= 255:
        raise FormatError("Star-switch timer must be an unsigned parameter byte")
    return 400 if raw in (0, 255) else raw * 10


@dataclass(frozen=True)
class NitroFile:
    file_id: int
    path: str
    offset: int
    size: int


def _component(name):
    if not name or name in (".", "..") or any(c in name for c in "/\\:\0"):
        raise FormatError(f"Unsafe NitroFS path component: {name!r}")
    return name


def nitrofs_files(rom):
    """Return path->NitroFile for named files, validating FNT/FAT without extraction."""
    _range(rom, 0, 0x80, "Nintendo DS header")
    fnt_offset, fnt_size, fat_offset, fat_size = _unpack("<4I", rom, 0x40, "NitroFS table pointers")
    _range(rom, fnt_offset, fnt_size, "NitroFS FNT")
    _range(rom, fat_offset, fat_size, "NitroFS FAT")
    if fat_size % 8 or fnt_size < 8:
        raise FormatError("Invalid NitroFS table size")
    fnt = rom[fnt_offset:fnt_offset + fnt_size]
    directory_count = _unpack("<H", fnt, 6, "NitroFS root directory count")[0]
    if not 1 <= directory_count <= 4096:
        raise FormatError("Invalid NitroFS directory count")
    _range(fnt, 0, directory_count * 8, "NitroFS directory table")
    fat = list(struct.iter_unpack("<2I", rom[fat_offset:fat_offset + fat_size]))
    for start, end in fat:
        if end < start:
            raise FormatError("NitroFS FAT entry has reversed bounds")
        _range(rom, start, end - start, "NitroFS FAT entry")
    result, ids, paths_lower = {}, set(), set()
    stack = [(0xF000, "", ())]
    while stack:
        directory_id, prefix, ancestors = stack.pop()
        index = directory_id - 0xF000
        if not 0 <= index < directory_count or directory_id in ancestors or len(ancestors) > 256:
            raise FormatError("NitroFS directory cycle/index invalid")
        subtable, first_file, _ = _unpack("<IHH", fnt, index * 8, "NitroFS directory node")
        if subtable < directory_count * 8:
            raise FormatError("NitroFS filename stream overlaps directory table")
        cursor, file_id = subtable, first_file
        while True:
            _range(fnt, cursor, 1, "NitroFS filename length")
            marker = fnt[cursor]
            cursor += 1
            if marker == 0:
                break
            length = marker & 0x7F
            if not length:
                raise FormatError("NitroFS filename is empty")
            _range(fnt, cursor, length, "NitroFS filename")
            name = _component(fnt[cursor:cursor + length].decode("shift_jis", errors="strict"))
            cursor += length
            path = prefix + name
            if marker & 0x80:
                child = _unpack("<H", fnt, cursor, "NitroFS child directory ID")[0]
                cursor += 2
                stack.append((child, path + "/", ancestors + (directory_id,)))
            else:
                if file_id >= len(fat) or file_id in ids:
                    raise FormatError("NitroFS file ID out of FAT range or duplicated")
                if path.casefold() in paths_lower:
                    raise FormatError("Duplicate/case-colliding NitroFS path")
                start, end = fat[file_id]
                result[path] = NitroFile(file_id, path, start, end - start)
                ids.add(file_id)
                paths_lower.add(path.casefold())
                file_id += 1
    return result


def decompress_lz10(data, *, max_output_size=256 * 1024 * 1024):
    """Nintendo LZ10; accepts SM64DS 'LZ77' wrapper, or raw uncompressed data."""
    data = bytes(data)
    wrapped = data.startswith(b"LZ77")
    if wrapped:
        data = data[4:]
    if not data or data[0] != 0x10:
        if wrapped:
            raise FormatError("SM64DS LZ77 wrapper has no LZ10 stream")
        return data
    _range(data, 0, 4, "DS LZ10 header")
    target = int.from_bytes(data[1:4], "little")
    if target > max_output_size:
        raise FormatError("DS LZ10 expansion exceeds configured limit")
    output = bytearray()
    cursor = 4
    while len(output) < target:
        _range(data, cursor, 1, "DS LZ10 flags")
        flags = data[cursor]
        cursor += 1
        for bit in range(7, -1, -1):
            if len(output) == target:
                break
            if flags & (1 << bit):
                token = _unpack(">H", data, cursor, "DS LZ10 back-reference")[0]
                cursor += 2
                count, distance = (token >> 12) + 3, (token & 4095) + 1
                if distance > len(output) or len(output) + count > target:
                    raise FormatError("DS LZ10 reference exceeds input/output window")
                period = output[-distance:]
                output.extend((period * ((count + distance - 1) // distance))[:count])
            else:
                _range(data, cursor, 1, "DS LZ10 literal")
                output.append(data[cursor])
                cursor += 1
    return bytes(output)


def parse_ds_kcl(data, scale=10.0, skip_degenerate=False):
    """SM64DS KCL: little endian, fixed-point positions/normals/prism lengths.

    Source editor coordinates are point/64000, normal/1024, length/65536000.
    scale=10 maps editor coordinates to the framework's approximate meters.
    Surface indices address the level overlay's CLPS table, not fixed meanings.
    Some stages store two bytes of padding after the normals; they are ignored. With
    `skip_degenerate`, prisms with zero length/area are dropped (and counted) instead of failing.
    """
    data = decompress_lz10(data)
    if not math.isfinite(scale) or scale <= 0:
        raise FormatError("SM64DS KCL scale must be finite and positive")
    _range(data, 0, 56, "SM64DS KCL header")
    points_at, normals_at, stored_prisms, octree_at = _unpack("<4I", data, 0, "SM64DS KCL offsets")
    prisms_at = stored_prisms + 16
    if not 56 <= points_at <= normals_at <= prisms_at <= octree_at <= len(data):
        raise FormatError("SM64DS KCL offsets are unordered or out of range")
    if (normals_at - points_at) % 12 or (prisms_at - normals_at) % 6 not in (0, 2) or (octree_at - prisms_at) % 16:
        raise FormatError("SM64DS KCL section length is misaligned")
    points = [tuple(v / 64000 for v in p) for p in struct.iter_unpack("<3i", data[points_at:normals_at])]
    normal_bytes = (prisms_at - normals_at) // 6 * 6
    normals = [tuple(v / 1024 for v in p) for p in struct.iter_unpack("<3h", data[normals_at:normals_at + normal_bytes])]
    vertices, triangles, surfaces, indices = [], [], [], []
    skipped = 0
    for number, row in enumerate(struct.iter_unpack("<I6H", data[prisms_at:octree_at])):
        stored_length, point_id, face_id, side_a, side_b, side_c, terrain = row
        if point_id >= len(points) or max(face_id, side_a, side_b, side_c) >= len(normals):
            raise FormatError(f"SM64DS prism {number}: vector ID out of range")
        length = stored_length / 65536000
        if length <= 0:
            if skip_degenerate:
                skipped += 1
                continue
            raise FormatError(f"SM64DS prism {number}: zero length")
        anchor, direction, far_plane = points[point_id], normals[face_id], normals[side_c]
        corners = [anchor]
        for edge_id in (side_b, side_a):
            tangent = _cross(direction, normals[edge_id])
            divisor = _dot(tangent, far_plane)
            if abs(divisor) < 1e-15:
                if skip_degenerate:
                    corners = None
                    break
                raise FormatError(f"SM64DS prism {number}: degenerate plane intersection")
            factor = length / divisor
            corners.append(tuple(anchor[i] + tangent[i] * factor for i in range(3)))
        if corners is None:
            skipped += 1
            continue
        ab = tuple(corners[1][i] - anchor[i] for i in range(3))
        ac = tuple(corners[2][i] - anchor[i] for i in range(3))
        normal = _cross(ab, ac)
        if _dot(normal, normal) < 1e-20:
            if skip_degenerate:
                skipped += 1
                continue
            raise FormatError(f"SM64DS prism {number}: zero area")
        if _dot(normal, direction) < 0:
            corners[1], corners[2] = corners[2], corners[1]
        first = len(vertices)
        vertices.extend([[v * scale for v in p] for p in corners])
        triangles.append([first, first + 1, first + 2])
        surfaces.append(f"SM64DS_CLPS_{terrain}")
        indices.append(terrain)
    if not triangles:
        raise FormatError("SM64DS KCL contains no triangle prisms")
    result = {"id": "sm64ds_ttc_static_collision", "vertices": vertices, "triangles": triangles,
            "surfaces": surfaces, "metadata": {"format": "SM64DS fixed-point KCL", "scale": scale,
                "position_divisor": 64000, "normal_divisor": 1024, "length_divisor": 65536000,
                "position_count": len(points), "normal_count": len(normals), "prism_count": len(triangles),
                "clps_indices": indices, "clps_semantics_resolved": False, "original_octree_imported": False}}
    if skip_degenerate:
        result["metadata"]["skipped_degenerate_prisms"] = skipped
    return result


def _fallback_spawn(mesh):
    """Inspection spawn, deliberately not presented as the original entrance."""
    candidates = []
    for index, triangle in enumerate(mesh["triangles"]):
        if mesh["surfaces"][index] == "SM64DS_CLPS_0":
            continue  # TTC's broad bottom plane is unsuitable for inspection.
        points = [mesh["vertices"][i] for i in triangle]
        ab = [points[1][i] - points[0][i] for i in range(3)]
        ac = [points[2][i] - points[0][i] for i in range(3)]
        normal = _cross(ab, ac)
        magnitude = math.sqrt(_dot(normal, normal))
        if magnitude > 1 and normal[1] / magnitude > .999:
            center = [sum(p[i] for p in points) / 3 for i in range(3)]
            candidates.append((center[1], -magnitude, center))
    if not candidates:
        raise FormatError("No horizontal inspection floor; provide --spawn X Y Z")
    center = min(candidates)[2]
    return [center[0], center[1] + .55, center[2]]


def import_rom(rom_path, *, scale=10.0, spawn=None):
    rom_path = Path(rom_path)
    rom = rom_path.read_bytes()
    if rom[:12] != b"S.MARIO64DS\0":
        raise FormatError("ROM title is not Super Mario 64 DS")
    files = nitrofs_files(rom)
    if TTC_PATH not in files:
        raise FormatError(f"Tick Tock Clock KCL not found: {TTC_PATH}")
    entry = files[TTC_PATH]
    raw = rom[entry.offset:entry.offset + entry.size]
    decoded = decompress_lz10(raw)
    mesh = parse_ds_kcl(decoded, scale)
    initial = list(spawn) if spawn is not None else _fallback_spawn(mesh)
    if len(initial) != 3 or not all(math.isfinite(v) for v in initial):
        raise FormatError("Spawn requires three finite center coordinates")
    vertices = mesh["vertices"] + [initial]
    bounds = {"min": [min(p[i] for p in vertices) - 15 for i in range(3)],
              "max": [max(p[i] for p in vertices) + 15 for i in range(3)]}
    level = {"schema_version": 1, "id": "tick_tock_clock_ds_static_import", "name": "Tick Tock Clock DS — genuine static collision",
        "game": "Super Mario 64 DS", "physics_profile": "mario64_ds", "description": "Genuine local-ROM static collision. Original entities, moving mechanisms and game physics are not reconstructed.",
        "spawn": {"position": initial, "yaw": 0}, "bounds": bounds, "max_steps": 7200,
        "default_variant": "static_inspection", "variants": [{"id": "static_inspection", "name": "Static geometry inspection", "time_scale": 1}],
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]}, "gravity_fields": [], "platforms": [], "meshes": [mesh],
        "collectibles": [], "enemies": [], "hazards": [],
        "provenance": {"kind": "imported_static_geometry", "fidelity": "genuine_static_kcl_only_unvalidated",
            "source_rom": {"path": str(rom_path.resolve()), "sha256": hashlib.sha256(rom).hexdigest(), "size": len(rom),
                           "game_code": rom[12:16].decode("ascii", errors="replace"), "revision": rom[0x1E]},
            "source_file": {"path": entry.path, "file_id": entry.file_id, "offset": entry.offset, "size": entry.size,
                            "sha256": hashlib.sha256(raw).hexdigest(), "decoded_sha256": hashlib.sha256(decoded).hexdigest()},
            "format_references": FORMAT_REFERENCES,
            "rights_notice": "Nintendo game-derived data, outside the framework MIT license. Only the user's local ROM was read; it was not modified."},
        "metadata": {"units": "approximate meters", "nitrofs_named_file_count": len(files), "source_static_geometry": True,
            "original_dynamic_geometry": False, "original_entities": False, "original_movement_physics": False,
            "original_spawn": False, "spawn_source": "explicit override" if spawn is not None else "lowest nonzero-CLPS horizontal triangle inspection centroid",
            "import_report": {"unsupported_records": [
                {"kind": "level_overlay", "reason": "Original entrances, objects, missions and CLPS surface meanings live in level-overlay data; not decoded by this static importer."},
                {"kind": "dynamic_objects", "reason": "Clock mechanisms use separate collision resources and runtime transforms; absent from this static mesh."},
                {"kind": "character_physics", "reason": "Framework DS profile is a simplified movement model; DS character switching and abilities are not original implementations."}]},
            "limitations": ["This file is static inspection geometry, not a complete playable DS mission.",
                            "CLPS indices remain labels; death, friction and surface-specific effects are not inferred.",
                            "Default spawn is a supported inspection platform, not the original game entrance.",
                            "Scale maps SM64DSe coordinate units to approximate framework meters and is explicitly editable."]}}
    add_ds_player(level, rom, files, scale)
    return level, rom, files


# ---------------------------------------------------------------------------
# Original level-overlay data (entrances, objects, CLPS, mechanisms) -- levels/ttc_ds_original.json
# ---------------------------------------------------------------------------
OVERLAY_REFERENCES = [
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/include/LVL_Overlay.h",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/include/CLPS.h",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/stages/LevelObjects.cpp",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/actors/d_a_coin.cpp",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/actors/d_a_star.cpp",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/actors/d_a_obj_bc_switch.cpp",
    "https://github.com/tangosdev/sm64ds-decomp/blob/main/src/game/actors/d_a_obj_switch.cpp",
    "https://github.com/tangosdev/sm64ds-decomp/tree/main/src/game/actors (d_a_obj_ct_*.cpp mechanisms)",
    "https://github.com/Gota7/SM64DSe-Ultimate/blob/master/assets/objectdb.xml",
]
# Object id -> (actor id, internal name, display name), from SM64DSe-Ultimate objectdb.xml for the ids
# that occur in TTC. Names are reference labels. The actor ids are cross-checked against
# sObjToActorIdTable as read from the ROM; they are never used instead of it.
OBJECT_REFERENCE = {
    0: (191, "PLAYER", "Player"), 15: (200, "KURIBO", "Goomba"), 19: (206, "BOMBHEI", "Bob-omb"),
    20: (181, "RED_BOMBHEI", "Bob-omb Buddy"), 30: (20, "HATENA_BLOCK", "? Block"), 31: (21, "ITEM_BLOCK", "! Block"),
    37: (288, "COIN", "Yellow Coin"), 38: (289, "RED_COIN", "Red Coin"), 39: (290, "BLUE_COIN", "Blue Coin"),
    44: (12, "STAR_SWITCH", "Star Switch"), 60: (177, "STAR_CAMERA", "Star Camera"), 61: (178, "STAR", "Power Star"),
    62: (179, "SILVER_STAR", "Silver Star"), 63: (180, "STARBASE", "Star Marker"), 66: (161, "DOSUN", "Thwomp"),
    76: (184, "TATEFUDA", "Sign Post"), 79: (297, "HEART", "Healing Heart"),
    86: (108, "CT_MECHA01", "TTC Mecha 01"), 88: (110, "CT_MECHA03", "TTC Mecha 03 (Pendulum)"),
    89: (111, "CT_MECHA04L", "TTC Mecha 04L (Large Conveyor Belt)"), 90: (112, "CT_MECHA04S", "TTC Mecha 04S (Small Conveyor Belt)"),
    91: (113, "CT_MECHA05", "TTC Mecha 05"), 92: (114, "CT_MECHA06", "TTC Mecha 06"),
    96: (118, "CT_MECHA09", "TTC Mecha 09"), 97: (119, "CT_MECHA10", "TTC Mecha 10"),
    98: (120, "CT_MECHA11", "TTC Mecha 11"), 99: (121, "CT_MECHA12L", "TTC Mecha 12L"), 100: (122, "CT_MECHA12S", "TTC Mecha 12S"),
    153: (266, "BIRIKYU", "Amp"), 161: (270, "KERONPA", "Flame Chomp"), 243: (287, "BAR", "Invisible Pole"),
    251: (238, "POPOI", "Heave Ho"), 254: (269, "OBJ_MARIO_CAP", "Cap"), 284: (17, "BLOCK_LL", "Black Brick Block"),
    305: (10, "BC_SWITCH", "Blue Coin Switch"), 315: (357, "ENEMY_SWITCH", "Enemy Switch Tag"), 316: (358, "ENEMY_CREATE", "Enemy Spawner"),
}
STAR_IDS = range(1, 8)
CLOCKS = mechanisms.CLOCKS
BLUE_COIN_DEFAULT_FRAMES = 250  # d_a_obj_bc_switch.cpp: seed 0/0xFF -> 250; otherwise (param >> 8 & 0xFF) * 10
STAND_ON_RADIUS = 1.52          # d_a_obj_switch.cpp: switch registers the player within 0x98000 (152 units)
STAR_RADIUS = 1.0               # d_a_star.cpp: collision cylinder radius 0x64000 (100 units)
# Dropping Mario on the blocks in the game: each is placed by the middle of its base, turned by its record's yaw.
ITEM_BLOCK_SIZE = [1.4, 1.5, 1.4]
BRICK_SIZE = [3.0, 3.0, 3.0]
# A ground pound that lands on a block stops at its solid side, so the block is hit from this far outside it. In the game a pound on
# top breaks an item block, and so does a head from below, which is not modelled.
BLOCK_TOUCH = 0.02
BRICK_KCL = "data/normal_obj/obj_block/broken_block_ll.kcl"
BLOCK_NOTE = "Solid block until it breaks. The game loads its collision only while the player is near; here it always stands."
UNSUPPORTED_REASONS = {
    "mechanism_visual": "Decorative TTC gear: the ROM ships only a model (no .kcl) for this actor, so there is nothing to collide with.",
    "star_logic": "Star camera/marker/switch helper whose behavior is expressed by the imported goal star; kept raw.",
    "enemy": "No framework enemy kind reproduces this actor (Amp, Flame Chomp, Heave-Ho or spawner logic); kept raw.",
    "block": "Block contents are a power-up, a 1-up or Wario-only logic; the framework has no equivalent.",
    "no_equivalent": "No equivalent framework entity; record preserved.",
    "player": "Additional entrance slot (other players); only entrance 0 / player 0 is the spawn.",
    "metadata": "Level metadata (camera/minimap/fog/view) has no framework equivalent; record preserved.",
    "coin": "Coin type other than permanent type 1 (bounce/timed behavior) is not modeled.",
}
REASON_BY_NAME = {"STAR_CAMERA": "star_logic", "KERONPA": "enemy", "BIRIKYU": "enemy", "POPOI": "enemy",
                  "ENEMY_SWITCH": "enemy", "ENEMY_CREATE": "enemy", "HATENA_BLOCK": "block", "ITEM_BLOCK": "block",
                  "BLOCK_LL": "block", "PLAYER": "player", "CT_MECHA12L": "mechanism_visual", "CT_MECHA12S": "mechanism_visual"}
ENEMY_KINDS = {"KURIBO": "goomba", "BOMBHEI": "bobomb", "DOSUN": "thwomp"}
AMP_NOTE = ("daBrq_c's orbit, contact cylinder and shock (src/sim/ds_amp.rs). The game updates an Amp only while its "
            "camera sees it; here it always moves.")
SIGN_KCL = "data/normal_obj/obj_tatefuda/obj_tatefuda.kcl"
SIGN_LOAD_SCALE = 0x199 / 0x1000
# USA Rev 1 overlay 2 offset verified from the live sign collider's CLPS handle.
SIGN_CLPS_OFFSET = 0x5EE48
SIGN_NOTE = ("Idle sign-post collision from the local ROM. Dialogue, pounding, carrying, breaking, "
             "and respawning are outside this adapter.")
HEAVE_HO_THROW_NOTE = ("Fixed Heave-Ho with the source throw cylinder and player launch. "
                       "Wandering, chasing, grab animation, and actor collision remain open.")
HEAVE_HO_MOTION_NOTE = ("Heave-Ho wander, chase, grab and pause with the source timings. "
                        "Terrain uses simulator probes, and camera clipping and animation remain open.")
FLAME_CHOMP_NOTE = ("Flame Chomp aimed shots and homing projectiles at the DS control rate. "
                    "Terrain contact and damage use the simulator; camera clipping, Yoshi and Mega remain open.")
ENEMY_SPAWNER_NOTE = ("Reusable enemy tag and event-linked Bob-omb spawner. The lit Bob-omb chases, falls, "
                     "and detonates; terrain and damage use the simulator's contact rules.")
ENEMY_NOTE = ("Position and kind only: the framework enemy is stationary, so the original AI is not reproduced "
              "(same convention as the N64 importer).")


def _nibbles(value):
    return [(value >> shift) & 0xF for shift in (12, 8, 4, 0)]


def decode_object_param(name, param):
    """Parameter fields documented by objectdb.xml / the decompiled actors; the raw value is always kept."""
    fields = {"raw": param, "nibbles_msb_first": _nibbles(param)}
    if name == "COIN":
        fields.update(type=param & 0xF, act_nibble=(param >> 4) & 0xF)
    elif name == "RED_COIN":
        fields.update(type=param & 0xF, star_filter=(param >> 4) & 7)  # d_a_coin.cpp: mSpawnFilter
    elif name == "BLUE_COIN":
        fields.update(type=param & 0xF, match_event=(param >> 4) & 0xF)
    elif name in ("STAR", "SILVER_STAR", "STARBASE"):
        fields.update(kind=(param >> 4) & 0xF, star_id=param & 0xF)  # d_a_star.cpp: kind / StarID
    elif name == "STAR_CAMERA":
        fields.update(star_id=param & 0xF)
    elif name in ("HATENA_BLOCK", "ITEM_BLOCK"):
        fields.update(contents=param & 0xFF, amount_or_star_id=param >> 8)
    elif name == "STAR_SWITCH":
        fields.update(star_id=param & 0xF, time_limit_raw=(param >> 8) & 0xFF)
    elif name == "BC_SWITCH":
        seed = (param >> 8) & 0xFF
        fields.update(match_event=param & 0xF, time_seed=seed,
                      coin_frames=BLUE_COIN_DEFAULT_FRAMES if seed in (0, 0xFF) else seed * 10)
    elif name == "OBJ_MARIO_CAP":
        fields.update(cap_type=param & 0xFF, character=(param >> 8) & 0xF)
    elif name == "BAR":
        fields.update(height_parameter=param & 0xFF, height_units=max(1, ((param & 0xFF) - 10) * 10),
                      handstand=bool(param & 0x100))
    elif name == "BIRIKYU":
        fields.update(path_diameter_tenths=param & 0xF)
    elif name and name.startswith("CT_MECHA"):
        fields.update(low_byte=param & 0xFF, high_byte=(param >> 8) & 0xFF)
    return fields


def add_ds_player(level, rom, files, scale):
    """Give a DS level the player figures read from the ROM, with the measured responses."""
    import ds_player_params
    try:
        overlays = read_ttc_level_data(rom, files)["decoded_overlays"]
    except FormatError:
        return level  # No overlay table to read the player figures from.
    if 2 not in overlays:
        return level
    try:
        physics, gravity, evidence = ds_player_params.from_overlay(overlays[2], scale)
    except ValueError as exc:
        raise FormatError(str(exc)) from exc
    level["player_physics"] = physics
    level["gravity"] = {"mode": "uniform", "vector": [0, -gravity, 0]}
    level["metadata"]["player_parameter_adapter"] = evidence
    return add_measured_responses(level)


def read_ttc_level_data(rom, files):
    """Locate and decode TTC's level overlay without relying on fixed overlay numbers/offsets."""
    overlays = level_data.parse_overlay_table(rom)
    decoded_overlays, stored_overlays = {}, {}
    for overlay in overlays:
        stored_overlays[overlay.overlay_id], decoded_overlays[overlay.overlay_id] = level_data.overlay_bytes(rom, overlay)
    decoded0 = decoded_overlays[0]
    table = level_data.find_internal_file_table(decoded0, overlays[0].ram_address)
    internal_ids = {}
    for number, path in enumerate(table["paths"]):
        internal_ids.setdefault(path, number)
    missing = [path for path in TTC_DESCRIPTOR_FILES if path not in internal_ids or path not in files]
    if missing:
        raise FormatError(f"TTC files missing from the internal table or NitroFS: {missing}")
    ids = [internal_ids[path] for path in TTC_DESCRIPTOR_FILES]
    matches = []
    for overlay in overlays:
        for offset in level_data.find_level_descriptor(decoded_overlays[overlay.overlay_id], overlay.ram_address, ids):
            matches.append((overlay, offset))
    if len(matches) != 1:
        raise FormatError(f"Expected exactly one TTC LVL_Overlay descriptor, found {len(matches)}")
    overlay, offset = matches[0]
    data = decoded_overlays[overlay.overlay_id]
    parsed = level_data.parse_level_overlay(data, overlay.ram_address, offset)
    actor_table = None
    if len(overlays) > 2:
        anchors = {object_id: values[0] for object_id, values in OBJECT_REFERENCE.items()}
        try:
            actor_table = level_data.locate_object_actor_table(decoded_overlays[2], overlays[2].ram_address, anchors)
            actor_table["overlay_id"] = overlays[2].overlay_id
            actor_table["overlay_stored_sha256"] = level_data.sha256(stored_overlays[2])
        except FormatError:
            actor_table = None
    return {"overlay": overlay, "stored": stored_overlays[overlay.overlay_id], "decoded": data, "parsed": parsed,
            "internal_ids": ids, "internal_paths": internal_ids, "internal_table_offset": table["offset"],
            "internal_table_size": len(table["paths"]), "overlay0_stored_sha256": level_data.sha256(stored_overlays[0]),
            "actor_table": actor_table, "overlays": overlays, "decoded_overlays": decoded_overlays,
            "stored_overlays": stored_overlays}


def _scaled_position(position, scale):
    """Object s16 coordinates are thousandths of the KCL editor unit (verified against TTC floors)."""
    return [round(value / 1000 * scale, 6) for value in position]


def _block_centre(record, size, scale):
    x, y, z = _scaled_position(record["position"], scale)
    return [x, round(y + size[1] / 2, 6), z]


def _variant_names(stars, clocks=None):
    clocks = CLOCKS if clocks is None else clocks
    return [f"star_{number}_{clock}" for number in sorted(stars) for clock in clocks]


def _variants_for(stars):
    """Entity variants for a set of star ids; an empty list means 'every variant'."""
    stars = set(stars)
    return [] if stars == set(STAR_IDS) else _variant_names(stars)


def add_hundred_coin_objectives(level, scale):
    """Keep each original star filter/clock while selecting the coin-star goal.

    This is a runtime-created actor, not an object-table placement. Its source
    spawns STAR(param=0x20) at player.y + 300 after GiveCoins reaches 100 and
    latches event 0x1f. The generic one-shot requirement spawn models that latch;
    the star's original launch/landing/camera states remain unported.
    """
    aliases = {variant["id"]: "hundred_coins_" + variant["id"]
               for variant in level["variants"]}
    for family in ("platforms", "meshes", "collectibles", "switches", "breakables",
                   "enemies", "hazards", "poles", "hearts", "ds_enemy_spawners"):
        for entity in level.get(family, []):
            selected = entity.get("variants", [])
            if selected:
                entity["variants"] = selected + [aliases[v] for v in selected]
    goal_id = "ds_ttc_hundred_coin_star"
    level["collectibles"].append({
        "id": goal_id, "kind": "star", "position": level["spawn"]["position"],
        "radius": STAR_RADIUS, "value": 1, "variants": list(aliases.values()),
        "requires": {"coins": 100},
        "spawn": {"trigger": "requirements", "at": "player",
                  "offset": [0, round(300 / 1000 * scale, 6), 0]},
        "source": {
            "runtime_actor": True, "actor_id": 0xb2, "param": 0x20,
            "event_bit": 0x1f, "source_height_units": 300,
            "reference": "https://github.com/tangosdev/sm64ds-decomp/blob/e29f4f2b4dcee20c50d8515196a2bba345ca965e/src/game/actors/d_a_coin.cpp",
            "function": "func_ov002_020b18f0", "fidelity": "reference_approximation",
            "notice": "One-shot 100-coin requirement and source spawn offset. Original launch/landing motion, camera and save flags are not ported; the framework player uses a body-centre anchor.",
        },
    })
    level["variants"].extend({
        "id": aliases[v["id"]],
        "name": "100 coins · " + v["name"],
        "time_scale": v["time_scale"], "goal_star": goal_id,
    } for v in list(level["variants"]))
    level["metadata"]["hundred_coin_objectives"] = {
        "entry_variants": {alias: original for original, alias in aliases.items()},
        "notice": "Each objective keeps the corresponding gCurrentStarId and clock filters. This selects a training goal; it does not introduce a new original-game mission filter or establish completion.",
    }
    level["metadata"]["import_report"]["counts"]["collectibles"] = len(level["collectibles"])


def enrich_object_records(parsed, actor_table):
    """Attach actor ids (ROM table), reference names and decoded parameters to every object record."""
    actor_ids = actor_table["actor_ids"] if actor_table else None
    for table in parsed["object_tables"]:
        for sub in table["sub_tables"]:
            for record in sub["records"]:
                if sub["category_name"] not in ("standard", "entrance", "simple"):
                    continue
                object_id = record["object_id"]
                reference = OBJECT_REFERENCE.get(object_id)
                rom_actor = actor_ids[object_id] if actor_ids is not None and object_id < len(actor_ids) else None
                name = reference[1] if reference else None
                record["actor_id"] = rom_actor
                record["reference"] = ({"internal_name": reference[1], "display_name": reference[2],
                                        "actor_id": reference[0], "source": "SM64DSe-Ultimate objectdb.xml",
                                        "rom_actor_matches": rom_actor == reference[0] if rom_actor is not None else None}
                                       if reference else None)
                record["param_fields"] = decode_object_param(name or "", record["param"])
                record["star_filter"] = sub["star_filter"]
                record["area"] = table["area"]
    return parsed


def _entity_id(prefix, record, table, sub):
    area = "g" if table["area"] < 0 else str(table["area"])
    return f"ds_ttc_{prefix}_a{area}_t{sub['index']}_{record['index']:03d}"


def _records(parsed):
    for table in parsed["object_tables"]:
        for sub in table["sub_tables"]:
            for record in sub["records"]:
                name = (record.get("reference") or {}).get("internal_name")
                base = {"area": table["area"], "category": sub["category_name"], "star_filter": sub["star_filter"],
                        "table_index": sub["index"], "index": record["index"], "overlay_offset": record["overlay_offset"],
                        "ram_address": record["ram_address"], "sha256": record["sha256"]}
                if "object_id" in record:
                    base.update(object_id=record["object_id"], actor_id=record.get("actor_id"), internal_name=name)
                yield table, sub, record, name, base


def _source(record, sub):
    return {"overlay_offset": record["overlay_offset"], "sha256": record["sha256"], "param": record["param"],
            "star_filter": sub["star_filter"]}


def _allowed(sub, extra=None):
    stars = set(STAR_IDS)
    if sub["star_filter"]:
        stars &= {sub["star_filter"]}
    if extra is not None:
        stars &= set(extra)
    return stars


def build_playable_entities(parsed, scale, *, amps=False, signs=False, heave_ho_throw=False, heave_ho_motion=False,
                            flame_chomp=False, enemy_spawners=False, source_switches=False):
    """Framework entities for the original records, each tagged exact/approximate in the import report."""
    out = {"collectibles": [], "switches": [], "breakables": [], "enemies": [], "poles": [], "hearts": [], "spawn": None, "goals": {},
           "mapped": [], "unsupported": []}
    records = list(_records(parsed))
    pos = lambda record: _scaled_position(record["position"], scale)

    def mapped(base, entity, reason, fidelity):
        out["mapped"].append({**base, "entity": entity, "fidelity": fidelity, "reason": reason})

    red_coins = {}
    for table, sub, record, name, base in records:
        if name == "RED_COIN" and record["param_fields"]["type"] == 1:
            red_coins.setdefault(record["param_fields"]["star_filter"], []).append(record)
    bc_switch = {}
    for table, sub, record, name, base in records:
        if name == "BC_SWITCH":
            fields = record["param_fields"]
            switch_id = _entity_id("blue_coin_switch", record, table, sub)
            out["switches"].append({"id": switch_id, "kind": "step", "position": pos(record),
                                    "radius": STAND_ON_RADIUS, "variants": _variants_for(_allowed(sub)),
                                    **({"ds_switch": {"switch_type": 2, "time_limit_raw": fields["time_seed"], "unit_scale": scale / 1000}} if source_switches else {}),
                                    "source": {**_source(record, sub), "fidelity": "source_state_machine" if source_switches else "reference_approximation",
                                               "notice": "daObjSwitch_c 5-state machine (5-frame debounce, 3-frame press/release, underwater Metal gate, re-arming)." if source_switches else "Standing on or ground-pounding the reference sensor activates the switch. Original switch collision and animation are not ported."}})
            bc_switch[fields["match_event"]] = (switch_id, fields["coin_frames"], base, sub)  # 30 FPS logic == framework step
            mapped(base, switch_id, "Blue-coin switch (event bit = param & 15).", "reference_approximation")
    star_switch = {}
    for table, sub, record, name, base in records:
        if name == "STAR_SWITCH":
            fields = record["param_fields"]
            switch_id = _entity_id("star_switch", record, table, sub)
            frames = star_switch_frames(fields["time_limit_raw"])
            out["switches"].append({"id": switch_id, "kind": "step", "position": pos(record),
                                    "radius": STAND_ON_RADIUS, "variants": _variants_for(_allowed(sub, {fields["star_id"]})),
                                    **({"ds_switch": {"switch_type": 2, "time_limit_raw": fields["time_limit_raw"], "unit_scale": scale / 1000}} if source_switches else {}),
                                    "source": {**_source(record, sub), "fidelity": "source_state_machine" if source_switches else "reference_approximation",
                                               "notice": "daObjSwitch_c 5-state machine (5-frame debounce, 3-frame press/release, underwater Metal gate, re-arming)." if source_switches else "Standing on or ground-pounding the reference sensor activates the switch. Original switch collision and animation are not ported."}})
            out["switches"][-1]["source"]["nominal_lifetime_frames"] = frames
            out["switches"][-1]["source"]["timer_source"] = STAR_SWITCH_TIMING_SOURCE
            star_switch[fields["star_id"]] = (switch_id, frames)
            mapped(base, switch_id, "Star switch (reveals the caged star of the same star id).", "reference_approximation")

    def add_star(star_id, record, table, sub, base, requires=None, spawn=None, kind_note=""):
        identifier = _entity_id(f"star_{star_id}", record, table, sub)
        star = {"id": identifier, "kind": "star", "position": pos(record), "radius": STAR_RADIUS, "value": 1,
                "variants": _variant_names({star_id}), "source": {**_source(record, sub), "star_id": star_id, "note": kind_note}}
        if requires:
            star["requires"] = requires
        if spawn:
            star["spawn"] = spawn
        out["collectibles"].append(star)
        out["goals"][star_id] = identifier
        return identifier

    silver = [r for r in records if r[3] == "SILVER_STAR"]
    for table, sub, record, name, base in records:
        fields = record.get("param_fields", {})
        if "object_id" not in record:
            out["unsupported"].append({**base, "reason": UNSUPPORTED_REASONS["metadata"]})
            continue
        if sub["category_name"] == "entrance":
            if out["spawn"] is None and table["area"] < 0 and sub["star_filter"] == 0 and name == "PLAYER":
                position = pos(record)
                out["spawn"] = {"position": [position[0], round(position[1] + .55, 6), position[2]],
                                "yaw": math.radians(record["rotation_degrees"][1]), "entrance_position": position}
                mapped(base, "spawn", "Entrance table index 0, player 0 (entranceIndex assumed 0).", "exact_position")
            else:
                out["unsupported"].append({**base, "reason": UNSUPPORTED_REASONS["player"]})
            continue
        if name in ("COIN", "RED_COIN"):
            stars = _allowed(sub, {fields["star_filter"]} if name == "RED_COIN" else None)
            if fields["type"] != 1 or not stars:
                out["unsupported"].append({**base, "reason": UNSUPPORTED_REASONS["coin"] if stars else
                                           "The record's star filter and its table's star filter never coincide."})
                continue
            kind = "coin" if name == "COIN" else "red_coin"
            identifier = _entity_id(kind, record, table, sub)
            out["collectibles"].append({"id": identifier, "kind": kind, "position": pos(record), "radius": .34,
                                        "value": 1 if kind == "coin" else 2, "variants": _variants_for(stars),
                                        "source": _source(record, sub)})
            mapped(base, identifier, "Permanent stationary coin (type 1); star-ID filter expressed as variants.", "exact_position")
        elif name == "BLUE_COIN":
            event = fields["match_event"]
            if fields["type"] != 1 or event not in bc_switch or not _allowed(sub):
                out["unsupported"].append({**base, "reason": "Blue coin without a matching switch or of a non-switch type."})
                continue
            switch_id, lifetime, _, _ = bc_switch[event]
            identifier = _entity_id("blue_coin", record, table, sub)
            out["collectibles"].append({"id": identifier, "kind": "coin", "position": pos(record), "radius": .34, "value": 5,
                                        "variants": _variants_for(_allowed(sub)),
                                        "spawn": {"trigger": "switch", "source": switch_id, "at": "authored", "lifetime_steps": lifetime},
                                        "source": {**_source(record, sub), "match_event": event}})
            mapped(base, identifier, "Blue coin (type 1): appears while the matching switch timer runs.", "reference_approximation")
        elif name == "STAR" and fields["kind"] == 0 and sub["star_filter"] == 0 and fields["star_id"] in STAR_IDS:
            add_star(fields["star_id"], record, table, sub, base, kind_note="Direct Power Star (kind 0)")
            mapped(base, out["goals"][fields["star_id"]], "Direct star; goal of the variants with the same star id.", "exact_position")
        elif name == "STAR" and fields["kind"] == 6 and fields["star_id"] in STAR_IDS:
            count = len([s for s in silver if s[2]["param_fields"]["star_id"] == fields["star_id"]])
            add_star(fields["star_id"], record, table, sub, base, requires={"stars": count},
                     spawn={"trigger": "requirements", "at": "authored"},
                     kind_note="Star Sphere (kind 6): appears once the Silver Stars are collected")
            mapped(base, out["goals"][fields["star_id"]], f"Star sphere; requires {count} Silver Stars.", "reference_approximation")
        elif name == "SILVER_STAR" and fields["star_id"] in STAR_IDS and _allowed(sub, {fields["star_id"]}):
            identifier = _entity_id(f"silver_star_{fields['star_id']}", record, table, sub)
            out["collectibles"].append({"id": identifier, "kind": "star", "position": pos(record), "radius": STAR_RADIUS,
                                        "value": 1, "variants": _variant_names({fields["star_id"]}),
                                        "source": {**_source(record, sub), "silver_star": True,
                                                   "note": "Silver Star: counted as a framework star (not the goal) to gate the star sphere."}})
            from sm64ds_silver_star import NOTICE as silver_notice
            mapped(base, identifier, silver_notice, "reference_approximation")
        elif name == "STARBASE" and fields["kind"] == 0 and fields["star_id"] in red_coins:
            needed = len(red_coins[fields["star_id"]])
            add_star(fields["star_id"], record, table, sub, base, requires={"red_coins": needed},
                     spawn={"trigger": "requirements", "at": "authored"},
                     kind_note="Star Marker (kind 0) where the red-coin star lands (SpawnRedCoinStarIfNecessary)")
            mapped(base, out["goals"][fields["star_id"]], f"Red-coin star at its marker; requires {needed} red coins.", "reference_approximation")
        elif name == "STARBASE" and fields["kind"] == 6 and fields["star_id"] in star_switch:
            source_id, lifetime = star_switch[fields["star_id"]]
            add_star(fields["star_id"], record, table, sub, base,
                     spawn={"trigger": "switch", "source": source_id, "at": "authored", "lifetime_steps": lifetime},
                     kind_note="Switch star (marker kind 6): revealed by the matching switch, with its nominal 30-FPS lifetime. Original press/appearance delays, rearming and frame ordering are not ported.")
            mapped(base, out["goals"][fields["star_id"]], "Caged star at its marker, revealed by the star switch.", "reference_approximation")
        elif name in ("ITEM_BLOCK", "HATENA_BLOCK") and fields["contents"] == 0 and fields["amount_or_star_id"] not in (0, 0xFF):
            box_id = _entity_id("block", record, table, sub)
            position = _block_centre(record, ITEM_BLOCK_SIZE, scale)
            out["breakables"].append({"id": box_id, "kind": "box", "position": position, "size": list(ITEM_BLOCK_SIZE),
                                      "attack": "head_hit", "break_signal": f"{box_id}_broken", "variants": _variants_for(_allowed(sub)), "source": {**_source(record, sub), "fidelity": "reference_approximation"}})
            coin_id = _entity_id("block_coins", record, table, sub)
            out["collectibles"].append({"id": coin_id, "kind": "coin", "position": position, "radius": .34,
                                        "value": fields["amount_or_star_id"], "variants": _variants_for(_allowed(sub)),
                                        "spawn": {"trigger": "breakable", "source": box_id, "at": "source"},
                                        "source": {**_source(record, sub), "coin_amount": fields["amount_or_star_id"]}})
            mapped(base, box_id, f"Coin block ({fields['amount_or_star_id']} coins); broken by a head hit from below or ground pound from above.", "reference_approximation")
        elif name == "OBJ_MARIO_CAP" and fields["character"] in (0, 1, 2):
            identifier = _entity_id("cap", record, table, sub)
            out["collectibles"].append({"id":identifier,"kind":("cap_mario","cap_luigi","cap_wario")[fields["character"]],
                "position":pos(record),"radius":.4,"variants":_variants_for(_allowed(sub)),
                "source":{**_source(record,sub),"notice":"Original placement and character nibble; reference contact/transform/damage reset. Actor cap states and respawn remain unported."}})
            mapped(base,identifier,"Character cap with native DS transformation.","reference_approximation")
        elif name in ("ITEM_BLOCK", "HATENA_BLOCK") and fields["contents"] in (2, 4, 5, 6):
            box_id = _entity_id("power_block", record, table, sub)
            out["breakables"].append({"id":box_id,"kind":"box","position":_block_centre(record, ITEM_BLOCK_SIZE, scale),
                "size":list(ITEM_BLOCK_SIZE),"break_signal":f"{box_id}_broken","attack":"any","variants":_variants_for(_allowed(sub)),"source":_source(record,sub)})
            kind = {2:"one_up",4:"mega_mushroom",5:"feather_flower",6:"power_flower"}[fields["contents"]]
            identifier = _entity_id(kind, record, table, sub)
            out["collectibles"].append({"id":identifier,"kind":kind,"position":pos(record),"radius":.4,
                "variants":_variants_for(_allowed(sub)),"spawn":{"trigger":"breakable","source":box_id,"at":"source"},
                "source":{**_source(record,sub),"notice":"Source prize table; reference head-hit/ground-pound contact. Pop arc and block regeneration are unported."}})
            mapped(base,identifier,"Source block prize adapted to native power-up interaction.","reference_approximation")
        elif name == "BLOCK_LL":
            identifier = _entity_id("wario_brick", record, table, sub)
            out["breakables"].append({"id":identifier,"kind":"box","position":_block_centre(record, BRICK_SIZE, scale),
                "size":list(BRICK_SIZE),"break_signal":f"{identifier}_broken","attack":"wario","variants":_variants_for(_allowed(sub)),"source":_source(record,sub)})
            mapped(base,identifier,"Wario-only ground-pound brick; reference geometry and contact.","reference_approximation")
        elif name == "BAR":
            identifier = _entity_id("pole", record, table, sub)
            out["poles"].append({"id": identifier, "position": pos(record), "height": fields["height_units"] * scale / 1000,
                                 "radius": (0x35555 / 4096) * scale / 1000, "variants": _variants_for(_allowed(sub)),
                                 "source": {**_source(record, sub), "height_units": fields["height_units"], "handstand": fields["handstand"],
                                            "notice": "Source daBar_c cylinder dimensions; reference climbing/kick controls. The headstand state is not ported."}})
            mapped(base, identifier, "Invisible pole: height=max(1,10*(low byte-10)), radius=0x35555/4096 world units.", "exact_geometry_reference_player")
        elif name == "HEART":
            identifier = _entity_id("heart", record, table, sub)
            p=pos(record)
            out["hearts"].append({"id":identifier,"position":[p[0],p[1]+60*scale/1000,p[2]],"radius":60*scale/1000,
                                  "kind":"ds","variants":_variants_for(_allowed(sub)),
                                  "source":{**_source(record,sub),"notice":"Sphere approximation of the radius-60/height-120 source cylinder; heal on entry, then every 90 frames with speed-scaled amount."}})
            mapped(base,identifier,"DS heart cadence/amount with reference contact geometry.","reference_approximation")
        elif name == "DOSUN":
            mapped(base, _entity_id("thwomp", record, table, sub), thwomp.NOTICE,
                   "source_nominal_cycle_reference_contact")
        elif signs and name == "TATEFUDA":
            continue  # handled by the sign collision builder
        elif enemy_spawners and name in ("ENEMY_SWITCH", "ENEMY_CREATE"):
            continue  # handled by the paired switch and spawner builder
        elif flame_chomp and name == "KERONPA":
            enemy_id = _entity_id("flame_chomp", record, table, sub)
            unit_scale = scale / 1000
            out["enemies"].append({"id": enemy_id, "kind": "ds_flame", "position": pos(record),
                                   "radius": 50 * unit_scale, "health": 1,
                                   "variants": _variants_for(_allowed(sub)),
                                   "ds_flame": {"yaw": record["rotation_raw"][1], "unit_scale": unit_scale},
                                   "source": {**_source(record, sub), "notice": FLAME_CHOMP_NOTE}})
            mapped(base, enemy_id, FLAME_CHOMP_NOTE, "source_firing_reference_contact")
        elif (heave_ho_throw or heave_ho_motion) and name == "POPOI":
            enemy_id = _entity_id("heave_ho", record, table, sub)
            unit_scale = scale / 1000
            throw = {"yaw": record["rotation_raw"][1], "unit_scale": unit_scale}
            note = HEAVE_HO_THROW_NOTE
            if heave_ho_motion:
                throw["mobile"] = True
                note = HEAVE_HO_MOTION_NOTE
            out["enemies"].append({"id": enemy_id, "kind": "ds_thrower", "position": pos(record),
                                   "radius": 82 * unit_scale, "health": 1,
                                   "variants": _variants_for(_allowed(sub)), "ds_throw": throw,
                                   "source": {**_source(record, sub), "notice": note}})
            fidelity = "source_throw_reference_contact" if heave_ho_motion else "source_throw_reference_trigger"
            mapped(base, enemy_id, note, fidelity)
        elif amps and name == "BIRIKYU":
            enemy_id = _entity_id("amp", record, table, sub)
            unit_scale = scale / 1000
            out["enemies"].append({"id": enemy_id, "kind": "ds_amp", "position": pos(record),
                                   "radius": 45 * unit_scale, "health": 1,
                                   "variants": _variants_for(_allowed(sub)),
                                   "ds_amp": {"param": record["param"] & 0xFF, "unit_scale": unit_scale},
                                   "source": {**_source(record, sub), "fidelity": "source_actor_compared_with_the_game",
                                              "notice": AMP_NOTE}})
            mapped(base, enemy_id, AMP_NOTE, "source_actor_compared_with_the_game")
        elif name in ENEMY_KINDS:
            enemy_id = _entity_id(ENEMY_KINDS[name], record, table, sub)
            out["enemies"].append({"id": enemy_id, "kind": ENEMY_KINDS[name], "position": pos(record), "radius": .5, "health": 1,
                                   "speed": 0.0, "patrol": [], "variants": _variants_for(_allowed(sub)),
                                   "source": {**_source(record, sub), "fidelity": "reference_approximation", "notice": ENEMY_NOTE}})
            mapped(base, enemy_id, ENEMY_NOTE, "reference_approximation")
        elif name in ("BC_SWITCH", "STAR_SWITCH"):
            continue  # mapped in the switch pre-pass
        elif name and name.startswith("CT_MECHA") and name not in mechanisms.VISUAL_ONLY:
            continue  # handled by the mechanism builder (meshes)
        else:
            reason = REASON_BY_NAME.get(name)
            if name == "STARBASE" or name == "STAR":
                reason = "star_logic"
            out["unsupported"].append({**base, "reason": UNSUPPORTED_REASONS[reason or "no_equivalent"]})
    return out


def _asset_entry(path, files, rom):
    entry = files[path]
    return {"path": path, "file_id": entry.file_id, "size": entry.size,
            "sha256": hashlib.sha256(rom[entry.offset:entry.offset + entry.size]).hexdigest()}


def build_enemy_spawners(parsed, scale):
    """Match reusable tags to spawners by area, star filter and event bit."""
    tags, creates = {}, []
    for table, sub, record, name, base in _records(parsed):
        key = (table["area"], sub["star_filter"])
        if name == "ENEMY_SWITCH":
            event = record["param"] & 0x1F
            if not record["param"] & 0x20 or key + (event,) in tags:
                raise FormatError("The DS enemy spawner adapter requires unique reusable tags")
            tags[key + (event,)] = (record, base)
        elif name == "ENEMY_CREATE":
            event = record["rotation_raw"][2] & 0x1F
            creates.append((key + (event,), table, sub, record, base))

    spawners, mapped, used = [], [], set()
    for key, table, sub, record, base in creates:
        if key not in tags:
            raise FormatError("DS enemy spawner has no matching reusable tag")
        tag, tag_base = tags[key]
        width, height, duration = tag["rotation_raw"]
        if width < 0 or height < 0:
            raise FormatError("DS enemy tag has invalid collision dimensions")
        unit = scale / 1000
        identifier = _entity_id("enemy_spawner", record, table, sub)
        spawners.append({"id": identifier, "position": _scaled_position(record["position"], scale),
                         "yaw": record["rotation_raw"][1], "unit_scale": unit,
                         "tag_position": _scaled_position(tag["position"], scale),
                         "tag_radius": (width + 1) * 100 * unit,
                         "tag_height": (height + 1) * 200 * unit,
                         "hold_controls": duration if duration > 0 else 150,
                         "variants": _variants_for(_allowed(sub))})
        provenance = {"entity": identifier, "event_bit": key[-1], "reason": ENEMY_SPAWNER_NOTE,
                      "fidelity": "source_event_reference_contact"}
        mapped.append({**base, **provenance})
        if key not in used:
            mapped.append({**tag_base, **provenance})
            used.add(key)
    if tags.keys() - used:
        raise FormatError("DS enemy tag has no matching spawner")
    return spawners, mapped


def build_sign_meshes(parsed, files, rom, ttc, scale, static_mesh):
    """Import the idle collider for the sign records in this level."""
    records = [row for row in _records(parsed) if row[3] == "TATEFUDA"]
    if not records:
        return [], []
    if SIGN_KCL not in files or SIGN_KCL not in ttc["internal_paths"]:
        raise FormatError(f"Sign collision {SIGN_KCL} missing from NitroFS or the internal table")
    entry = files[SIGN_KCL]
    kcl = parse_ds_kcl(rom[entry.offset:entry.offset + entry.size], scale * SIGN_LOAD_SCALE)
    asset = {**_asset_entry(SIGN_KCL, files, rom), "internal_file_id": ttc["internal_paths"][SIGN_KCL]}
    meshes, mapped = [], []
    for table, sub, record, name, base in records:
        position = _scaled_position(record["position"], scale)
        x, y, z = position
        # InitResources checks down from 100 game units above the sign's placement.
        probe = [x, y + scale / 10, z]
        ground = thwomp.static_floor_below(static_mesh, probe)
        if ground is not None:
            position[1] = round(ground, 6)
        identifier = _entity_id("sign", record, table, sub)
        meshes.append({
            "id": identifier, "position": position,
            "rotation": [0, round(mechanisms.angle_radians(record["rotation_raw"][1]), 9), 0],
            "variants": _variants_for(_allowed(sub)),
            "vertices": [[round(c, 6) for c in vertex] for vertex in kcl["vertices"]],
            "triangles": kcl["triangles"],
            "surfaces": [f"SM64DS_{name}_CLPS_{i}" for i in kcl["metadata"]["clps_indices"]],
            "source": {**_source(record, sub), "internal_name": name, "asset": asset,
                       "collision_load_scale": SIGN_LOAD_SCALE, "ground_probe": probe, "notice": SIGN_NOTE},
        })
        mapped.append({**base, "entity": identifier, "fidelity": "source_idle_collision_reference_contact",
                       "reason": SIGN_NOTE})
    return meshes, mapped


def build_block_meshes(parsed, breakables):
    """The solid sides of the item blocks and of Wario's bricks, which go when the block breaks."""
    records = {_entity_id(prefix, record, table, sub): (record, name) for table, sub, record, name, _ in _records(parsed)
               for prefix in ("block", "power_block", "wario_brick")}
    meshes = []
    for block in breakables:
        record, name = records[block["id"]]
        x, y, z = (side / 2 for side in block["size"])
        source = {"internal_name": name, "notice": BLOCK_NOTE}
        if name == "BLOCK_LL":
            source["kcl"] = BRICK_KCL
        meshes.append({
            "id": f"{block['id']}_solid", "position": block["position"], "variants": block["variants"],
            "rotation": [0, round(mechanisms.angle_radians(record["rotation_raw"][1]), 9), 0],
            "vertices": [[a, b, c] for a in (-x, x) for b in (-y, y) for c in (-z, z)],
            "triangles": [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
            "surfaces": [], "block_signal": block["break_signal"], "source": source,
        })
        block["size"] = [round(side + 2 * BLOCK_TOUCH, 6) for side in block["size"]]
    return meshes


def build_mechanism_meshes(parsed, files, rom, ttc, tables, scale, *, sampled_hand=False, source_actors=False):
    """One mesh per mechanism record and clock setting, from the actor's own KCL and the ROM tables."""
    meshes, mapped, assets = [], [], {}
    ids = ttc["internal_paths"]
    for table, sub, record, name, base in _records(parsed):
        if not name or not name.startswith("CT_MECHA"):
            continue
        if name in mechanisms.VISUAL_ONLY:
            folder = mechanisms.VISUAL_ONLY[name]
            prefix = f"data/special_obj/{folder}/"
            if not any(path.startswith(prefix) and path.endswith(".kcl") for path in files):
                assets.setdefault(name, {"role": "visual only (model, no collision)",
                                         "assets": [_asset_entry(p, files, rom) for p in sorted(files) if p.startswith(prefix)]})
                continue
        folder = mechanisms.ASSET_FOLDERS[name]
        kcl_path = f"data/special_obj/{folder}/{folder}.kcl"
        if kcl_path not in files or kcl_path not in ids:
            raise FormatError(f"Mechanism collision {kcl_path} missing from NitroFS or the internal table")
        owner = mechanisms.ASSET_OWNER.get(name)
        if owner:
            owner_id, _ = mechanisms.find_overlay_base(ttc["decoded_overlays"], owner)
            pair = [ids[kcl_path] - 1, ids[kcl_path]]  # model then collision ids are consecutive in the table
            if not mechanisms.asset_ids_present(ttc["decoded_overlays"][owner_id], pair):
                raise FormatError(f"{name}: asset ids {pair} not referenced by overlay {owner_id}")
        entry = files[kcl_path]
        raw = rom[entry.offset:entry.offset + entry.size]
        kcl_scale = scale * mechanisms.KCL_SCALE[name]
        kcl = parse_ds_kcl(raw, kcl_scale)
        assets[name] = {"association": "folder named after the actor (internal name); asset ids cross-checked in the "
                                       "owning overlay where one exists", "kcl": {**_asset_entry(kcl_path, files, rom),
                        "internal_file_id": ids[kcl_path], "load_scale": mechanisms.KCL_SCALE[name]}}
        if record["rotation_raw"][0] or record["rotation_raw"][2]:
            raise FormatError(f"{name}: non-yaw initial rotation is not supported")
        for clock in CLOCKS:
            setting = mechanisms.CLOCK_SETTING[clock]
            rotation, motion, surface, offset, info = mechanisms.motion_for(
                name, setting, record, tables, scale, sampled_hand=sampled_hand, source_actors=source_actors
            )
            position = _scaled_position(record["position"], scale)
            mesh_position = [round(position[i] + offset[i], 6) for i in range(3)]
            if motion is not None and motion.get("path"):
                motion["path"] = [[round(position[i] + p[i], 6) for i in range(3)] for p in motion["path"]]
            mesh = {"id": _entity_id(f"mech_{name.lower()}", record, table, sub) + f"_{clock}",
                    "vertices": [[round(c, 6) for c in v] for v in kcl["vertices"]], "triangles": kcl["triangles"],
                    "surfaces": [f"SM64DS_{name}_CLPS_{i}" for i in kcl["metadata"]["clps_indices"]],
                    "variants": _variant_names(STAR_IDS, (clock,)), "position": mesh_position,
                    "rotation": [round(v, 9) for v in rotation]}
            if motion is not None:
                mesh["motion"] = motion
            if any(surface):
                mesh["surface_velocity"] = [round(v, 6) for v in surface]
            mesh["source"] = {**_source(record, sub), "internal_name": name, "kcl": kcl_path, "area": table["area"]}
            mesh["motion_reference"] = info
            meshes.append(mesh)
        mapped.append({**base, "entity": "meshes per clock setting", "fidelity": "see motion_reference",
                       "reason": "Actor collision mesh at the original position/yaw with motion from the decoded ROM tables."})
    return meshes, mapped, assets


def prism_depth(rom, files, path):
    """How far behind a face the game still pushes a body out: the fifth word of the ``.kcl`` header, in file units."""
    entry = files[path]
    data = decompress_lz10(rom[entry.offset:entry.offset + entry.size])
    return _unpack("<i", data, 16, "SM64DS KCL depth")[0] / 65536000


def add_game_body(level, rom, files, scale):
    """Give the level what the game's own collision needs (``player_physics.ds_body``).

    Every mesh gets the prism depth of its file, and a moving one whose file the actor loads scaled the scale in
    4,096ths; a clock hand gets the yaw it was placed at, from which the game first turns it to zero. The controls
    become the directional pad with the run button, the fifth action the attack button, and the clock runs as measured.
    """
    level.setdefault("player_physics", {}).update(ds_motion=True, ds_body=True, ds_pad=True,
                                                       ds_attack=True)
    level["ds_measured_clock"] = True
    for pole in level.get("poles", []):
        # Only the game's own Mario climbs as the game does, so the other levels stay as they were.
        pole["handstand"] = pole["source"]["handstand"]
        pole["source"]["notice"] = "Source daBar_c cylinder dimensions; the game's own climbing and handstand."
    depths = {}
    for mesh in level["meshes"]:
        source = mesh.get("source", {})
        name = source.get("internal_name")
        path = source.get("kcl") or (SIGN_KCL if name == "TATEFUDA" else TTC_PATH)
        load = {"DOSUN": thwomp.LOAD_SCALE, "TATEFUDA": SIGN_LOAD_SCALE}.get(name, mechanisms.KCL_SCALE.get(name, 1.0))
        if path not in depths:
            depths[path] = prism_depth(rom, files, path)
        mesh["ds_depth"] = round(depths[path] * load * scale, 6)
        motion = mesh.get("motion") or {}
        if load != 1.0 and ("ds_clock" in motion or "ds_thwomp" in motion):
            mesh["ds_scale"] = round(load * 4096)
        if motion.get("ds_clock", {}).get("actor") == "hand":
            start = round(mesh["rotation"][1] / math.tau * 65536)
            if start:
                motion["ds_clock"]["start"] = start


def build_thwomp_meshes(parsed, files, rom, ttc, scale, static_mesh):
    """DOSUN's own collision, with a bounded port of its untriggered cycle."""
    records = [row for row in _records(parsed) if row[3] == "DOSUN"]
    if not records:
        return [], {}
    ids = ttc["internal_paths"]
    for path in (thwomp.BMD, thwomp.BTP, thwomp.KCL):
        if path not in files or path not in ids:
            raise FormatError(f"DS Thwomp asset missing from NitroFS/internal table: {path}")
    owners = [(i, data) for i, data in ttc["decoded_overlays"].items()
              if b"7daDsn_c\0" in data and mechanisms.asset_ids_present(
                  data, [ids[thwomp.BMD], ids[thwomp.BTP], ids[thwomp.KCL]])]
    if len(owners) != 1:
        raise FormatError("DS Thwomp resource owner is not uniquely verified")
    owner_id, _ = owners[0]
    entry = files[thwomp.KCL]
    kcl = parse_ds_kcl(rom[entry.offset:entry.offset + entry.size], scale * thwomp.LOAD_SCALE)
    if not set(kcl["metadata"]["clps_indices"]) <= {0, 1}:
        raise FormatError("DS Thwomp KCL attributes exceed the leaf's two CLPS entries")
    entry = files[thwomp.BTP]
    texture = decompress_lz10(rom[entry.offset:entry.offset + entry.size])
    _range(texture, 0, 0x24, "DS Thwomp texture header")
    frames = struct.unpack_from("<H", texture)[0]
    if not frames:
        raise FormatError("DS Thwomp texture sequence is empty")
    assets = {"source": thwomp.SOURCE, "owner_overlay": owner_id,
              "owner_stored_sha256": level_data.sha256(ttc["stored_overlays"][owner_id]),
              "files": [{**_asset_entry(path, files, rom), "internal_file_id": ids[path]}
                        for path in (thwomp.BMD, thwomp.BTP, thwomp.KCL)],
              "collision_load_scale": thwomp.LOAD_SCALE,
              "texture_frames": frames, "notice": thwomp.NOTICE}
    meshes = []
    for table, sub, record, _, _ in records:
        if record["rotation_raw"][0] or record["rotation_raw"][2]:
            raise FormatError("DS Thwomp initial rotation must be yaw only")
        position = _scaled_position(record["position"], scale)
        ground = round(thwomp.static_floor(static_mesh, position, scale / 1000), 6)
        identifier = _entity_id("thwomp", record, table, sub)
        meshes.append({
            "id": identifier, "position": position,
            "rotation": [0, round(mechanisms.angle_radians(record["rotation_raw"][1]), 9), 0],
            "variants": _variants_for(_allowed(sub)),
            "vertices": [[round(c, 6) for c in v] for v in kcl["vertices"]],
            "triangles": kcl["triangles"],
            "surfaces": [f"SM64DS_DOSUN_CLPS_{i}" for i in kcl["metadata"]["clps_indices"]],
            "motion": {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0,
                       "ds_thwomp": {"unit_scale": scale / 1000, "ground_y": ground,
                                     "rise_y": round(position[1] + 400 * scale / 1000, 6),
                                     "texture_frames": frames}},
            "source": {**_source(record, sub), "internal_name": "DOSUN", "kcl": thwomp.KCL,
                       "source_contract": thwomp.SOURCE, "collision_load_scale": thwomp.LOAD_SCALE,
                       "ground_probe": {"position": [position[0], round(position[1] + 50 * scale / 1000, 6), position[2]],
                                        "height": ground, "scope": "upward_static_triangles_only"},
                       "fidelity": "source_nominal_cycle_reference_contact", "notice": thwomp.NOTICE},
        })
    return meshes, assets


def _mechanism_clps(ttc, tables_meta, *, include_resource_pointers=False):
    """Decode the CLPS blocks in overlay 35 and associate the ones used by mechanism meshes."""
    overlay = ttc["overlay"]
    data = ttc["decoded"]
    bases = tables_meta["bases"]
    base = bases["ov035"]["decompilation_base"]
    named = {name: address - base for name, address in mechanisms.MECHANISM_CLPS.items()}
    if include_resource_pointers:
        resources = bases["ov065"]
        resource_data = ttc["decoded_overlays"][resources["overlay_id"]]
        for name, address in mechanisms.MECHANISM_CLPS_POINTERS.items():
            offset = address - resources["decompilation_base"]
            _range(resource_data, offset, 4, f"{name} CLPS resource pointer")
            pointer, = struct.unpack_from("<I", resource_data, offset)
            named[name] = pointer - overlay.ram_address
    found = level_data.scan_clps_blocks(data, overlay.ram_address)
    for block in found:
        block["actor"] = next((n for n, off in named.items() if off == block["overlay_offset"]), None)
        block["is_level_clps"] = block["overlay_offset"] == ttc["parsed"]["clps"]["overlay_offset"]
    return found


def apply_clps_runtime(mesh, clps, prefix="SM64DS", indices=None):
    """Preserve CLPS indices, mark known surface types and return supported floor classes.

    daPly_c::func_ov002_020c0fb4 sends types 4/5 to death and type 1 to
    the lava state. Native contact death/burning damage is an adapter: the
    original proximity test, burn states and health timing are not reproduced.
    """
    indices = mesh.get("metadata", {}).get("clps_indices", []) if indices is None else indices
    fields = {entry["index"]: entry["fields"] for entry in clps["entries"]}
    if len(indices) != len(mesh["triangles"]) or any(i not in fields for i in indices):
        raise FormatError("KCL surface attributes do not match the associated CLPS block")
    suffix = {1: "_BURNING", 4: "_DEATH_PLANE", 5: "_DEATH_PLANE", 17: "_VANISH_CAP_WALL"}
    labels = {i: f"{prefix}_CLPS_{i}" + suffix.get(fields[i]["surface_type"], "") for i in sorted(set(indices))}
    mesh["surfaces"] = [labels[i] for i in indices]
    mesh.setdefault("metadata", {})["clps_runtime_mapping"] = [
        {"index": i, "surface_type": fields[i]["surface_type"], "label": label} for i, label in labels.items()]
    return {label: fields[i]["floor_class"] for i, label in labels.items() if fields[i]["floor_class"] <= 5}


def import_original_rom(rom_path, *, scale=10.0, sampled_hand=False, random_clock=False, source_actors=False,
                        amps=False, signs=False, heave_ho_throw=False, heave_ho_motion=False, flame_chomp=False,
                        enemy_spawners=False, floor_classes=False, source_switches=False, game_body=False):
    """Static KCL + original entrances/objects/CLPS/mechanisms from the user's local SM64DS ROM.

    ``random_clock`` adds the random clock setting (variants ``star_N_random``) and ``source_actors`` drives
    every mechanism of every clock by its source state machine instead of the mean-rate adapters. ``amps`` adds the
    Amps, which need the ported movement and turn ``player_physics.ds_motion`` on. ``signs`` imports
    the idle sign-post collider from the local ROM. ``heave_ho_throw`` enables the fixed throw sensor
    and the ported player movement. ``heave_ho_motion`` enables the mobile thrower. ``flame_chomp``
    adds the aimed fire emitter and its projectiles. ``enemy_spawners`` enables reusable enemy tags
    and their linked Bob-omb spawners. ``floor_classes`` enables the ported player movement and assigns
    CLPS floor classes to the level's static and actor collision surfaces. ``game_body`` moves the player
    through the level by the game's own collision too; it turns ``source_actors`` and ``floor_classes`` on.
    """
    if game_body:
        source_actors, floor_classes = "all", True
    global CLOCKS
    previous = CLOCKS
    CLOCKS = mechanisms.RANDOM_CLOCKS if random_clock else mechanisms.CLOCKS
    try:
        return _import_original_rom(rom_path, scale=scale, sampled_hand=sampled_hand,
                                    source_actors=source_actors, amps=amps, signs=signs,
                                    heave_ho_throw=heave_ho_throw, heave_ho_motion=heave_ho_motion,
                                    flame_chomp=flame_chomp, enemy_spawners=enemy_spawners,
                                    floor_classes=floor_classes, source_switches=source_switches,
                                    game_body=game_body)
    finally:
        CLOCKS = previous


def _import_original_rom(rom_path, *, scale, sampled_hand, source_actors, amps, signs, heave_ho_throw, heave_ho_motion,
                         flame_chomp, enemy_spawners, floor_classes, source_switches, game_body):
    rom_path = Path(rom_path)
    rom = rom_path.read_bytes()
    if rom[:12] != b"S.MARIO64DS\0":
        raise FormatError("ROM title is not Super Mario 64 DS")
    files = nitrofs_files(rom)
    if TTC_PATH not in files:
        raise FormatError(f"Tick Tock Clock KCL not found: {TTC_PATH}")
    entry = files[TTC_PATH]
    raw = rom[entry.offset:entry.offset + entry.size]
    decoded_kcl = decompress_lz10(raw)
    mesh = parse_ds_kcl(decoded_kcl, scale)
    ttc = read_ttc_level_data(rom, files)
    import ds_player_params
    player_physics,player_gravity,player_evidence=None,25.0,{"notice":"Player overlay absent; reference defaults retained"}
    if 2 in ttc["decoded_overlays"]:
        try:
            player_physics,player_gravity,player_evidence=ds_player_params.from_overlay(ttc["decoded_overlays"][2],scale)
        except ValueError as exc:
            raise FormatError(str(exc)) from exc
    parsed = enrich_object_records(ttc["parsed"], ttc["actor_table"])
    clps_count = parsed["clps"]["count"]
    if max(mesh["metadata"]["clps_indices"]) >= clps_count:
        raise FormatError("KCL attribute indexes beyond the level CLPS table")
    mesh["id"] = "sm64ds_ttc_static_collision"
    mesh["metadata"].update(clps_count=clps_count, clps_fields_decoded=True, clps_semantics_resolved=False,
                            clps_source_overlay_offset=parsed["clps"]["overlay_offset"])
    decoded_floor_classes = apply_clps_runtime(mesh, parsed["clps"])
    tables, tables_values, bases = mechanisms.read_tables(ttc["decoded_overlays"])
    tables_meta = {"tables": tables_values, "bases": bases}
    mech_meshes, mech_mapped, mech_assets = build_mechanism_meshes(
        parsed, files, rom, ttc, tables, scale, sampled_hand=sampled_hand, source_actors=source_actors
    )
    clps_blocks = _mechanism_clps(ttc, tables_meta, include_resource_pointers=floor_classes)
    actor_clps = {b["actor"]: b for b in clps_blocks if b["actor"]}
    built = build_playable_entities(parsed, scale, amps=amps, signs=signs,
                                    heave_ho_throw=heave_ho_throw, heave_ho_motion=heave_ho_motion,
                                    flame_chomp=flame_chomp, enemy_spawners=enemy_spawners,
                                    source_switches=source_switches)
    thwomp_meshes, thwomp_assets = build_thwomp_meshes(parsed, files, rom, ttc, scale, mesh)
    sign_meshes, sign_mapped = build_sign_meshes(parsed, files, rom, ttc, scale, mesh) if signs else ([], [])
    spawners, spawner_mapped = build_enemy_spawners(parsed, scale) if enemy_spawners else ([], [])
    spawn = built["spawn"]
    if spawn is None:
        raise FormatError("No player entrance found in the level-wide object table")
    built["mapped"].extend(mech_mapped)
    built["mapped"].extend(sign_mapped)
    built["mapped"].extend(spawner_mapped)
    all_actor_meshes = mech_meshes + thwomp_meshes + sign_meshes
    if floor_classes:
        overlays = {overlay.overlay_id: overlay for overlay in ttc["overlays"]}
        if thwomp_meshes:
            overlay = overlays[thwomp_assets["owner_overlay"]]
            blocks = level_data.scan_clps_blocks(ttc["decoded_overlays"][overlay.overlay_id], overlay.ram_address)
            if len(blocks) != 1 or blocks[0]["count"] != 2:
                raise FormatError("DOSUN requires one verified two-entry CLPS block in its resource overlay")
            actor_clps["DOSUN"] = blocks[0]
        if sign_meshes:
            if rom[12:16] != b"ASME" or rom[0x1E] != 1 or 2 not in overlays:
                raise FormatError("The TATEFUDA CLPS resource is verified for USA Rev 1 only")
            overlay = overlays[2]
            block = level_data.parse_clps(ttc["decoded_overlays"][2], overlay.ram_address,
                                          overlay.ram_address + SIGN_CLPS_OFFSET)
            if block["count"] != 1 or (block["entries"][0]["w0"], block["entries"][0]["w1"]) != (0x01000FC0, 0xFF):
                raise FormatError("TATEFUDA CLPS block differs from the live sign collider on USA Rev 1")
            actor_clps["TATEFUDA"] = block
    for part in all_actor_meshes:
        actor = part["source"]["internal_name"]
        if actor in actor_clps:
            indices = [int(surface.rsplit("_", 1)[1]) for surface in part["surfaces"]]
            decoded_floor_classes.update(apply_clps_runtime(part, actor_clps[actor], "SM64DS_" + actor, indices))
        elif floor_classes:
            raise FormatError(f"{actor} CLPS resource could not be resolved")
    all_actor_meshes += build_block_meshes(parsed, built["breakables"])
    actor_options = (("Amp", amps), ("Flame Chomp", flame_chomp), ("Heave-Ho", heave_ho_throw or heave_ho_motion),
                     ("signs", signs))
    unported_actors = [name for name, enabled in actor_options if not enabled]
    actor_note = ""
    if len(unported_actors) == 1:
        actor_note = f"{unported_actors[0]} remains unported. "
    elif unported_actors:
        actor_note = f"{', '.join(unported_actors[:-1])} and {unported_actors[-1]} remain unported. "
    points = ([p for m in [mesh] + mech_meshes for p in m["vertices"]] + [spawn["position"]] +
              [c["position"] for c in built["collectibles"]] + [e["position"] for e in built["enemies"]] +
              [b["position"] for b in built["breakables"]] + [s["position"] for s in built["switches"]])
    bounds = {"min": [min(p[i] for p in points) - 15 for i in range(3)], "max": [max(p[i] for p in points) + 15 for i in range(3)]}
    for moving in all_actor_meshes:  # include each mechanism's full reach
        radius = max(math.sqrt(sum(c * c for c in v)) for v in moving["vertices"])
        motion = moving.get("motion") or {}
        centers = [moving["position"]] + [list(p) for p in motion.get("path", [])]
        if motion.get("ds_thwomp"):
            centers += [[moving["position"][0], y, moving["position"][2]]
                        for y in (motion["ds_thwomp"]["ground_y"], motion["ds_thwomp"]["rise_y"])]
        extra = radius + (abs(motion.get("amplitude", 0.0)) if motion.get("kind") == "ping_pong" else 0.0)
        for center in centers:
            for i in range(3):
                bounds["min"][i] = min(bounds["min"][i], center[i] - extra - 1)
                bounds["max"][i] = max(bounds["max"][i], center[i] + extra + 1)
    overlay = ttc["overlay"]
    actor_table = ttc["actor_table"]
    object_count = sum(len(sub["records"]) for table in parsed["object_tables"] for sub in table["sub_tables"])
    sources = [{**overlay.as_dict(), "role": "TTC LVL_Overlay descriptor, CLPS, object tables and mecha10/11 actors",
                "stored_sha256": level_data.sha256(ttc["stored"]), "decoded_sha256": level_data.sha256(ttc["decoded"]),
                "descriptor_offset": parsed["descriptor"]["overlay_offset"]},
               {"overlay_id": 0, "role": "engine internal file-ID -> path table (locates the descriptor by file IDs)",
                "table_offset": ttc["internal_table_offset"], "table_entries": ttc["internal_table_size"],
                "stored_sha256": ttc["overlay0_stored_sha256"]}]
    if actor_table:
        sources.append({"overlay_id": actor_table["overlay_id"], "role": "sObjToActorIdTable (object id -> actor id)",
                        "table_offset": actor_table["overlay_offset"], "table_entries": len(actor_table["actor_ids"]),
                        "stored_sha256": actor_table["overlay_stored_sha256"],
                        "location": "unique match of documented anchors; every anchor verified"})
    for key, info in bases.items():
        if info["overlay_id"] != overlay.overlay_id:
            sources.append({"overlay_id": info["overlay_id"], "role": f"mechanism tables ({key})",
                            "decompilation_base": info["decompilation_base"],
                            "stored_sha256": level_data.sha256(ttc["stored_overlays"][info["overlay_id"]])})
    variants = [{"id": f"star_{n}_{clock}", "name": f"Star-ID filter {n}, clock {clock}", "time_scale": 1,
                 **({"goal_star": built["goals"][n]} if n in built["goals"] else {})}
                for n in STAR_IDS for clock in CLOCKS]
    level = {"schema_version": 1, "id": "tick_tock_clock_ds_original_overlay_data",
        "name": "Tick Tock Clock DS — original overlay data", "game": "Super Mario 64 DS", "physics_profile": "mario64_ds",
        "description": "Genuine DS static and mechanism collision plus entrance, object and CLPS records decoded from the "
                       "level overlay, with clock-setting variants and star goals. Original runtime behavior is approximated.",
        "spawn": {"position": spawn["position"], "yaw": spawn["yaw"]}, "bounds": bounds, "max_steps": 7200,
        "default_variant": "star_1_slow", "variants": variants,
        "gravity": {"mode": "uniform", "vector": [0, -player_gravity, 0]}, "gravity_fields": [], "platforms": [],
        "meshes": [mesh] + all_actor_meshes, "collectibles": built["collectibles"], "switches": built["switches"],
        "breakables": built["breakables"], "enemies": built["enemies"], "hazards": [], "poles":built["poles"], "hearts":built["hearts"],
        "provenance": {"kind": "imported_original_ds_level_overlay",
            "fidelity": "genuine_collision_and_overlay_records_reference_motion",
            "original_collision_data": True, "original_level_overlay_data": True, "original_dynamic_geometry": True,
            "original_movement_physics": False, "exact_original_runtime": False,
            "source_rom": {"path": str(rom_path.resolve()), "sha256": hashlib.sha256(rom).hexdigest(), "size": len(rom),
                           "game_code": rom[12:16].decode("ascii", errors="replace"), "revision": rom[0x1E]},
            "source_files": [{"path": entry.path, "file_id": entry.file_id, "offset": entry.offset, "size": entry.size,
                              "sha256": hashlib.sha256(raw).hexdigest(), "decoded_sha256": hashlib.sha256(decoded_kcl).hexdigest()}],
            "source_overlays": sources,
            "internal_file_ids": dict(zip(TTC_DESCRIPTOR_FILES, ttc["internal_ids"])),
            "format_references": FORMAT_REFERENCES + OVERLAY_REFERENCES,
            "rights_notice": "Nintendo game-derived data, outside the framework MIT license. Only the user's local ROM was read; it was not modified."},
        "metadata": {"units": "approximate meters", "nitrofs_named_file_count": len(files), "source_static_geometry": True,
            "original_dynamic_geometry": True, "original_entities": "complete_records_partial_behavior",
            "original_movement_physics": False,"player_parameter_adapter":player_evidence, "original_spawn": "entrance_table_index_0", "scale": scale,
            "frame_rate": {"frames_per_second": mechanisms.FPS, "evidence": mechanisms.FRAME_RATE_EVIDENCE},
            "position_conversion": "object s16 / 1000 * scale (same editor unit as KCL points / 64000 * scale); mechanism KCLs also apply the actor's load scale",
            "spawn_source": "level-wide entrance table, record 0 (player), +0.55 center offset; y not snapped to collision",
            "spawn_entrance_position": spawn["entrance_position"],
            "variant_semantics": ("star_N_clock: gCurrentStarId == N (LoadObjects filter, d_a_coin.cpp) and clock setting "
                                  "slow(0)/fast(1)/random(2)/stopped(3); the random setting draws from the level RNG, which the "
                                  "simulator seeds per episode and shares with the Thwomps"
                                  if "random" in CLOCKS else
                                  "star_N_clock: gCurrentStarId == N (LoadObjects filter, d_a_coin.cpp) and clock setting slow(0)/fast(1)/stopped(3); "
                                  "the random setting (2) uses the game RNG and is not reproducible"),
            "original_level_data": {
                "descriptor": parsed["descriptor"], "clps": parsed["clps"], "object_tables": parsed["object_tables"],
                "object_record_count": object_count,
                "object_actor_table": ({"overlay_offset": actor_table["overlay_offset"], "ram_address": actor_table["ram_address"],
                                        "entries": len(actor_table["actor_ids"]), "verified_against_reference": True}
                                       if actor_table else {"verified_against_reference": False}),
                "mechanism_tables": tables_meta, "mechanism_assets": mech_assets,
                "thwomp_assets": thwomp_assets,
                "clps_blocks_in_overlay": clps_blocks},
            "import_report": {"mapped_records": built["mapped"], "unsupported_records": built["unsupported"],
                "counts": {"records_total": object_count, "mapped": len(built["mapped"]),
                           "unsupported": len(built["unsupported"]), "collectibles": len(built["collectibles"]),
                           "switches": len(built["switches"]), "breakables": len(built["breakables"]),
                           "enemies": len(built["enemies"]), "poles":len(built["poles"]), "hearts":len(built["hearts"]),
                           "mechanism_meshes": len(mech_meshes), "thwomp_meshes": len(thwomp_meshes)}},
            "limitations": [
                "Stepped and piston-like mechanisms (CT_MECHA01, 05, 10) and the pendulum use mean-rate/sinusoid adapters "
                "(motion_reference.fidelity = reference_approximation); gears, platforms, conveyors and elevators are exact.",
                *(["The random clock (variants star_N_random) runs each mechanism's source state machine (ds_clock) with one RNG "
                   "stream seeded per episode. The original draws in actor update order and does not update belts that are off screen; "
                   "neither is reproduced, so a random clock here is a distribution over the game's, not a replay of one session."]
                  if "random" in CLOCKS else
                  ["The random clock setting (2) is not reproduced; there are no variants for it."]),
                "Goombas/Bob-omb remain stationary. Thwomp uses original KCL and its nominal untriggered cycle; "
                "egg/mega/clipping/crush and full RNG order remain unported. "
                f"{actor_note}"
                "Caps, power-up blocks and Wario bricks use reference interactions.",
                *([AMP_NOTE] if amps else []),
                *([SIGN_NOTE] if signs else []),
                *([HEAVE_HO_MOTION_NOTE] if heave_ho_motion else []),
                *([HEAVE_HO_THROW_NOTE] if heave_ho_throw and not heave_ho_motion else []),
                *([FLAME_CHOMP_NOTE] if flame_chomp else []),
                *([ENEMY_SPAWNER_NOTE] if enemy_spawners else []),
                "Switches accept standing or ground pound using reference contact sensors; original solid collision/animation is not ported.",
                ("CLPS death types 4/5, burning type 1 and vanish-wall type 17 use reference native contact effects. "
                 + ("The ported player uses decoded floor classes on static and actor meshes. "
                    "Special floor reactions, sound, camera and water are incomplete."
                    if floor_classes else "Other friction/sound/camera/water effects are not applied.")),
                "Poles use source cylinder dimensions with reference climbing; headstands are not ported. The heart uses source healing cadence/amount with reference sphere contact.",
                "Silver Stars are counted as non-goal framework stars to gate the star sphere.",
                "Coins use the framework's simplified pickup (heal/reward), not the DS coin actor."]}}
    level["character"] = "mario"
    level["metadata"]["available_characters"] = ["mario", "luigi", "wario", "yoshi"]
    level["metadata"]["character_adapter"] = {
        "source": "https://github.com/tangosdev/sm64ds-decomp/blob/e29f4f2b4dcee20c50d8515196a2bba345ca965e/src/game/player/d_a_ply_methods.cpp",
        "notice": "Source speed/jump ratios and Luigi backflip/Wario wall-jump constants; reference player state machine, Yoshi flutter and tongue. Select character at root or on a variant.",
    }
    if spawners:
        level["ds_enemy_spawners"] = spawners
    add_hundred_coin_objectives(level, scale)
    if player_physics is not None:level["player_physics"]=player_physics
    if floor_classes:
        level["ds_floor_classes"] = decoded_floor_classes
    if amps or heave_ho_throw or heave_ho_motion or floor_classes:
        level.setdefault("player_physics", {})["ds_motion"] = True
    # Mario's walk, run and jumps as measured in the game (docs/IMPORT_DS.md).
    add_measured_responses(level)
    if game_body:
        add_game_body(level, rom, files, scale)
    return level, rom, files


def _write_bytes(path, payload, force=False):
    path = Path(path)
    if path.exists() and not force:
        if path.read_bytes() == payload:
            return  # Extraction is resumable without overwriting different data.
        raise FormatError(f"Extraction output exists with different data: {path}; use --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if force:
            os.replace(temporary, path)
        elif os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_nitrofs(rom, files, directory, *, all_files=False, force=False):
    directory = Path(directory).resolve()
    extracted = []
    for path, entry in files.items():
        if not all_files and not path.startswith("data/stage/clock_tower/"):
            continue
        target = (directory / path).resolve()
        if not target.is_relative_to(directory):
            raise FormatError("Extraction path escapes output directory")
        payload = rom[entry.offset:entry.offset + entry.size]
        _write_bytes(target, payload, force)
        extracted.append({"path": path, "file_id": entry.file_id, "offset": entry.offset, "size": entry.size,
                          "sha256": hashlib.sha256(payload).hexdigest()})
    return extracted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("static", "original"), default="static",
                        help="static: KCL only (levels/ttc_ds_static.json); original: KCL plus entrances/objects/CLPS decoded "
                             "from the level overlay (levels/ttc_ds_original.json)")
    parser.add_argument("--scale", type=float, default=10)
    parser.add_argument("--sampled-hand", action="store_true",
                        help="Use 30 Hz angle samples for the fixed-clock hand in original mode")
    parser.add_argument("--random-clock", action="store_true",
                        help="Add the random clock setting (variants star_N_random) driven by the source state machines")
    parser.add_argument("--amps", action="store_true",
                        help="Add the Amps (original mode); they need the ported movement, which this turns on")
    parser.add_argument("--signs", action="store_true",
                        help="Import the sign posts' idle collision from the local ROM (original mode)")
    parser.add_argument("--heave-ho-throw", action="store_true",
                        help="Add the Heave-Ho throw at its placement and enable DS movement (original mode)")
    parser.add_argument("--heave-ho-motion", action="store_true",
                        help="Add the mobile Heave-Ho and enable DS movement (original mode)")
    parser.add_argument("--flame-chomp", action="store_true",
                        help="Add Flame Chomp and its aimed fire (original mode)")
    parser.add_argument("--enemy-spawners", action="store_true",
                        help="Add reusable enemy tags and their Bob-omb spawners (original mode)")
    parser.add_argument("--floor-classes", action="store_true",
                        help="Use decoded floor classes and enable DS movement (original mode)")
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player through the level by the game's own collision, with the directional pad and "
                             "the measured clock; implies --floor-classes and --source-actors all (original mode)")
    parser.add_argument("--source-switches", action="store_true",
                        help="Enable daObjSwitch_c 5-state debounce/rearming rules on switches (original mode)")
    parser.add_argument("--source-actors", nargs="?", const="all", choices=("all", "approximated"),
                        help="Drive the fixed clocks' mechanisms by their source state machines (original mode): "
                             "all of them, or only the ones a mean rate or a sine stood in for")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--extract-dir", type=Path, help="Optional local NitroFS extraction directory; compressed bytes preserved")
    parser.add_argument("--extract-all", action="store_true", help="Extract all named NitroFS files, otherwise only the TTC folder")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() and not args.force:
            raise FormatError(f"Output exists: {args.output}; use --force")
        if args.output.resolve() == args.rom.resolve():
            raise FormatError("Output must not be the input ROM")
        if args.mode == "original":
            if args.spawn is not None:
                raise FormatError("--spawn is not accepted in original mode: the spawn is the original entrance")
            level, rom, files = import_original_rom(
                args.rom, scale=args.scale, sampled_hand=args.sampled_hand,
                random_clock=args.random_clock, source_actors=args.source_actors, amps=args.amps, signs=args.signs,
                heave_ho_throw=args.heave_ho_throw, heave_ho_motion=args.heave_ho_motion, flame_chomp=args.flame_chomp,
                enemy_spawners=args.enemy_spawners, floor_classes=args.floor_classes,
                source_switches=args.source_switches, game_body=args.game_body
            )
        else:
            if any((args.sampled_hand, args.random_clock, args.source_actors, args.amps, args.signs,
                    args.heave_ho_throw, args.heave_ho_motion, args.flame_chomp, args.enemy_spawners,
                    args.floor_classes, args.source_switches, args.game_body)):
                raise FormatError("Clock, actor and floor-class options require original mode")
            level, rom, files = import_rom(args.rom, scale=args.scale, spawn=args.spawn)
        if args.extract_dir:
            extracted = extract_nitrofs(rom, files, args.extract_dir, all_files=args.extract_all, force=args.force)
            manifest = {"source_rom": level["provenance"]["source_rom"], "files": extracted,
                        "notice": "Read-only extraction from the local user-supplied ROM. Game-derived data is outside the framework MIT license."}
            manifest_path = args.extract_dir / "nitrofs_manifest.json"
            if manifest_path.exists():
                previous = json.loads(manifest_path.read_text(encoding="utf8"))
                if previous.get("source_rom", {}).get("sha256") != manifest["source_rom"]["sha256"] and not args.force:
                    raise FormatError("Extraction manifest belongs to a different ROM; use a new directory or --force")
                if previous.get("source_rom", {}).get("sha256") == manifest["source_rom"]["sha256"]:
                    merged = {entry["path"]: entry for entry in previous.get("files", [])}
                    merged.update({entry["path"]: entry for entry in extracted})
                    manifest["files"] = [merged[path] for path in sorted(merged)]
            write_atomic(manifest_path, manifest, force=args.force or manifest_path.exists())
        write_atomic(args.output, level, force=args.force)
        if args.mode == "original":
            counts = level["metadata"]["import_report"]["counts"]
            print(f"Imported genuine SM64DS TTC static collision ({len(level['meshes'][0]['triangles'])} triangles) and original overlay data: "
                  f"{counts['records_total']} records, {counts['collectibles']} collectibles -> {args.output}")
            print(f"{counts['mechanism_meshes']} mechanism meshes, {counts['switches']} switches, {counts['enemies']} enemies; "
                  f"{counts['unsupported']} records without a framework equivalent stay raw in metadata.import_report; "
                  "exact_original_runtime=false.")
        else:
            print(f"Imported genuine SM64DS TTC static collision: {len(level['meshes'][0]['triangles'])} triangles -> {args.output}")
            print(f"NitroFS: {len(files)} named files. Partial geometry import: original entities, CLPS meanings and dynamic mechanisms remain unimplemented.")
        return 0
    except (FormatError, ValueError, OSError, UnicodeError) as exc:
        print(f"SM64DS import failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
