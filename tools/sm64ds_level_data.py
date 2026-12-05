"""Read-only reader for Super Mario 64 DS level-overlay data (LVL_Overlay).

Only the user's local ROM is read; nothing is executed, patched or written back.
Implemented from the public decompilation headers (tangosdev/sm64ds-decomp:
include/LVL_Overlay.h, include/CLPS.h, src/game/stages/LevelObjects.cpp) and
checked against the bytes of the USA Rev 1 ROM, whose overlay addresses differ
from the decompilation's, so every pointer is validated instead of trusted.

Pipeline:
  1. ARM9 overlay table (ROM header 0x50) + FAT -> compressed overlay files.
  2. ARM9 "BLZ" backward-LZ decompression of the overlays.
  3. Overlay 0 holds the engine's internal file-name table. A level descriptor
     is identified by the four internal file IDs (model, collision, two minimap
     files) that the table assigns to the level's files, never by a fixed
     overlay number or offset.
  4. The descriptor carries pointers to the CLPS block, the level-wide object
     table and the per-area object tables.
"""
from __future__ import annotations

import hashlib
import struct

from galaxy_formats import FormatError, _range, _unpack

OVERLAY_TABLE_HEADER_OFFSET = 0x50
OVERLAY_ENTRY_SIZE = 32
FAT_HEADER_OFFSET = 0x48

# ObjSubTable category (low five bits of byte 0) -> (name, record size or None).
# Sizes of categories 0/1/5/6/9/10 come from the decompiled loaders (record
# structs in LVL_Overlay.h). 4/8/11/12/14 are the sizes observed in TTC, where the
# tables are contiguous with their neighbours; they are marked as such.
OBJECT_CATEGORIES = {
    0: ("standard", 16, "decomp"),
    1: ("entrance", 16, "decomp"),
    2: ("path_node", 6, "decomp"),
    3: ("path", 6, "decomp"),
    4: ("view", 14, "observed"),
    5: ("simple", 8, "decomp"),
    6: ("teleport_source", 8, "decomp"),
    7: ("teleport_destination", None, None),
    8: ("fog", 8, "observed"),
    9: ("door", 12, "decomp"),
    10: ("exit", 14, "decomp"),
    11: ("minimap_tile", 2, "observed"),
    12: ("minimap_scale", 2, "observed"),
    13: ("unused_13", None, None),
    14: ("star_camera", 4, "observed"),
}
CLPS_FIELD_REFERENCE = "include/CLPS.h accessors (sm64ds-decomp): masks are exact, meanings beyond the header comments are not inferred"


def sha256(data):
    return hashlib.sha256(bytes(data)).hexdigest()


class Overlay:
    """One ARM9 overlay table entry."""

    __slots__ = ("overlay_id", "ram_address", "ram_size", "bss_size", "static_init_start",
                 "static_init_end", "file_id", "stored_size", "compressed", "authenticated")

    def __init__(self, values):
        (self.overlay_id, self.ram_address, self.ram_size, self.bss_size, self.static_init_start,
         self.static_init_end, self.file_id, word) = values
        self.stored_size = word & 0xFFFFFF
        self.compressed = bool(word & 0x01000000)
        self.authenticated = bool(word & 0x02000000)

    def as_dict(self):
        return {"overlay_id": self.overlay_id, "ram_address": self.ram_address, "ram_size": self.ram_size,
                "bss_size": self.bss_size, "file_id": self.file_id, "stored_size": self.stored_size,
                "compressed": self.compressed}


def parse_overlay_table(rom):
    offset, size = _unpack("<2I", rom, OVERLAY_TABLE_HEADER_OFFSET, "ARM9 overlay table pointer")
    if size % OVERLAY_ENTRY_SIZE or size == 0:
        raise FormatError("ARM9 overlay table size is not a multiple of 32 bytes")
    _range(rom, offset, size, "ARM9 overlay table")
    result = []
    for index in range(size // OVERLAY_ENTRY_SIZE):
        entry = Overlay(struct.unpack_from("<8I", rom, offset + index * OVERLAY_ENTRY_SIZE))
        if entry.overlay_id != index:
            raise FormatError(f"ARM9 overlay table entry {index} declares ID {entry.overlay_id}")
        result.append(entry)
    return result


def decompress_blz(data, *, max_output_size=64 * 1024 * 1024):
    """Nintendo backward LZ (ARM9 'BLZ'); the stream is read from the footer down.

    Footer (last 8 bytes): u32 = header_length << 24 | encoded_length, u32 = extra
    bytes added by decompression. A zero extra length means the data is stored.
    """
    data = bytes(data)
    if len(data) < 8:
        raise FormatError("BLZ stream is shorter than its footer")
    word, extra = struct.unpack_from("<2I", data, len(data) - 8)
    if extra == 0:
        return data
    header_length, encoded_length = word >> 24, word & 0xFFFFFF
    size = len(data)
    if not 8 <= header_length <= size or not header_length <= encoded_length <= size:
        raise FormatError("BLZ footer lengths are inconsistent")
    total = size + extra
    if total > max_output_size:
        raise FormatError("BLZ expansion exceeds configured limit")
    out = bytearray(data) + bytearray(extra)
    floor = size - encoded_length  # first byte of the encoded region
    read = size - header_length - 1
    write = total - 1
    while write >= floor:
        if read < floor:
            raise FormatError("BLZ stream ended before the output was complete")
        flags = out[read]
        read -= 1
        for _ in range(8):
            if write < floor:
                break
            if flags & 0x80:
                if read - 1 < floor:
                    raise FormatError("BLZ truncated back-reference")
                token = out[read] << 8 | out[read - 1]
                read -= 2
                length, distance = (token >> 12) + 3, (token & 0xFFF) + 3
                if length > write - floor + 1 or write + distance >= total:
                    raise FormatError("BLZ back-reference leaves the output window")
                for _ in range(length):
                    out[write] = out[write + distance]
                    write -= 1
            else:
                if read < floor:
                    raise FormatError("BLZ truncated literal")
                out[write] = out[read]
                write -= 1
                read -= 1
            flags = (flags << 1) & 0xFF
    return bytes(out)


def overlay_bytes(rom, overlay):
    """Return (stored_bytes, decoded_bytes) for an overlay, validating the FAT entry."""
    fat_offset, fat_size = _unpack("<2I", rom, FAT_HEADER_OFFSET, "NitroFS FAT pointer")
    if overlay.file_id * 8 + 8 > fat_size:
        raise FormatError(f"Overlay {overlay.overlay_id}: file ID outside the FAT")
    start, end = _unpack("<2I", rom, fat_offset + overlay.file_id * 8, "overlay FAT entry")
    if end < start:
        raise FormatError(f"Overlay {overlay.overlay_id}: reversed FAT bounds")
    _range(rom, start, end - start, f"overlay {overlay.overlay_id}")
    stored = rom[start:end]
    decoded = decompress_blz(stored) if overlay.compressed else stored
    return stored, decoded


def find_internal_file_table(data, ram_base, *, minimum_entries=1000):
    """Locate the engine's internal file-ID -> path table in decompressed overlay 0.

    It is a run of >= minimum_entries consecutive 32-bit pointers to NUL-terminated
    printable ASCII paths. Index 0 is the first pointer of the run (the word before
    the run is not a pointer, so the numbering cannot be shifted). The caller must
    cross-check the resulting IDs, as the importer does with the level descriptor.
    """
    count = len(data) // 4
    words = struct.unpack_from(f"<{count}I", data)

    def path_at(word):
        offset = word - ram_base
        if not 0 < offset < len(data):
            return None
        end = data.find(b"\0", offset, offset + 256)
        if end <= offset:
            return None
        text = data[offset:end]
        if all(32 <= byte < 127 for byte in text):
            return text.decode("ascii")
        return None

    best = None
    index = 0
    while index < count:
        if path_at(words[index]) is None:
            index += 1
            continue
        start = index
        paths = []
        while index < count and (path := path_at(words[index])) is not None:
            paths.append(path)
            index += 1
        if len(paths) >= minimum_entries and (best is None or len(paths) > len(best[1])):
            best = (start * 4, paths)
    if best is None:
        raise FormatError("Internal file-name table not found in overlay 0")
    return {"offset": best[0], "paths": best[1]}


def _pointer(data, ram_base, value, label, *, size=0, allow_null=False):
    if value == 0 and allow_null:
        return None
    offset = value - ram_base
    if not 0 <= offset <= len(data) - size:
        raise FormatError(f"{label}: pointer {value:#x} falls outside the overlay")
    return offset


def find_level_descriptor(overlay_data, ram_base, ids):
    """Find LVL_Overlay records whose four file IDs equal ``ids`` and validate them.

    Layout (LVL_Overlay.h): clps*, objTable*, u16 model, u16 collision, u16
    minimap tiles, u16 minimap palette, areas*, u8 areaCount, u8 cameraFlags,
    s16 minimapScale. Returns offsets of every structurally valid match.
    """
    needle = struct.pack("<4H", *ids)
    matches = []
    at = overlay_data.find(needle)
    while at >= 0:
        start = at - 8
        if start >= 0 and start % 4 == 0 and start + 0x18 <= len(overlay_data):
            try:
                clps, table, *_ = struct.unpack_from("<2I", overlay_data, start)
                areas, count = struct.unpack_from("<IB", overlay_data, start + 0x10)
                clps_at = _pointer(overlay_data, ram_base, clps, "CLPS", size=8)
                _pointer(overlay_data, ram_base, table, "object table", size=8)
                if overlay_data[clps_at:clps_at + 4] == b"CLPS" and 0 < count < 64:
                    _pointer(overlay_data, ram_base, areas, "areas", size=count * 12)
                    matches.append(start)
            except FormatError:
                pass
        at = overlay_data.find(needle, at + 1)
    return matches


def parse_clps(data, ram_base, pointer):
    offset = _pointer(data, ram_base, pointer, "CLPS block", size=8)
    magic, stride, count = _unpack("<4sHH", data, offset, "CLPS header")
    if magic != b"CLPS" or stride != 8:
        raise FormatError("CLPS header magic/stride mismatch (expected 'CLPS', 8)")
    _range(data, offset + 8, count * 8, "CLPS entries")
    entries = []
    for index in range(count):
        at = offset + 8 + index * 8
        w0, w1 = struct.unpack_from("<2I", data, at)
        raw = data[at:at + 8]
        entries.append({
            "index": index, "overlay_offset": at, "ram_address": ram_base + at, "raw_hex": raw.hex(),
            "sha256": sha256(raw), "w0": w0, "w1": w1,
            "fields": {"sound_type": w0 & 0x1F, "water_flag": bool(w0 & 0x20), "view_id": (w0 >> 6) & 0x3F,
                       "floor_class": (w0 >> 12) & 7, "camera_behavior": (w0 >> 15) & 0xF,
                       "surface_type": (w0 >> 19) & 0x1F, "camera_pass_through": bool(w0 & 0x01000000),
                       "toxic": bool(w0 & 0x02000000), "camera_only": bool(w0 & 0x04000000),
                       "path_id": w1 & 0xFF, "path_id_none": (w1 & 0xFF) == 0xFF},
        })
    header = data[offset:offset + 8]
    return {"overlay_offset": offset, "ram_address": ram_base + offset, "stride": stride, "count": count,
            "header_hex": header.hex(), "field_reference": CLPS_FIELD_REFERENCE, "entries": entries}


def _signed(value):
    return value - 0x10000 if value >= 0x8000 else value


def _angle_degrees(value):
    return value * 360.0 / 65536.0


def decode_record(category, raw):
    """Decode one record of a known category; unknown layouts return {}."""
    if category in (0, 1):
        object_id, x, y, z, rx, ry, rz, param = struct.unpack("<H6hH", raw)
        return {"object_id": object_id, "position": [x, y, z], "rotation_raw": [rx, ry, rz],
                "rotation_degrees": [_angle_degrees(v) for v in (rx, ry, rz)], "param": param}
    if category == 2:
        x, y, z = struct.unpack("<3h", raw)
        return {"position": [x, y, z]}
    if category == 3:
        start_node, node_count, param1, param2, param3 = struct.unpack("<HBBBB", raw)
        return {
            "start_node": start_node,
            "node_count": node_count,
            "param1": param1,
            "param2": param2,
            "param3": param3,
        }
    if category == 5:
        word, x, y, z = struct.unpack("<H3h", raw)
        return {"object_id": word & 0x1FF, "param": word >> 9, "raw_word": word, "position": [x, y, z],
                "minimap_change_sentinel": (word & 0x1FF) == 0x1FF}
    if category == 6:
        x, y, z, param = struct.unpack("<3hH", raw)
        return {"position": [x, y, z], "param": param}
    if category == 9:
        x, y, z, angle, param, kind = struct.unpack("<4hHH", raw)
        return {"position": [x, y, z], "angle_raw": angle, "param": param, "type": kind & 0x1F, "type_word": kind}
    if category == 10:
        x, y, z, rx, ry = struct.unpack_from("<5h", raw)
        return {"position": [x, y, z], "rotation_raw": [rx, ry], "param_big_endian": int.from_bytes(raw[10:14], "big")}
    if category == 11:
        return {"tile_word": struct.unpack("<H", raw)[0]}
    if category == 12:
        return {"scale": struct.unpack("<h", raw)[0]}
    if category == 14:
        return {"word": struct.unpack("<I", raw)[0]}
    return {}


def parse_object_table(data, ram_base, pointer, area):
    offset = _pointer(data, ram_base, pointer, f"object table (area {area})", size=8)
    count, = _unpack("<H", data, offset, "object table count")
    entries = _pointer(data, ram_base, struct.unpack_from("<I", data, offset + 4)[0], "object sub-table array", size=count * 8)
    sub_tables = []
    for index in range(count):
        at = entries + index * 8
        head, number = struct.unpack_from("<BB", data, at)
        category, star_filter = head & 0x1F, (head >> 5) & 7
        pointer_value = struct.unpack_from("<I", data, at + 4)[0]
        name, size, size_source = OBJECT_CATEGORIES.get(category, (f"unknown_{category}", None, None))
        sub = {"index": index, "overlay_offset": at, "ram_address": ram_base + at, "raw_hex": data[at:at + 8].hex(),
               "category": category, "category_name": name, "star_filter": star_filter, "count": number,
               "entries_ram_address": pointer_value, "record_size": size, "record_size_source": size_source,
               "decoded": size is not None, "records": []}
        if category == 13 or (category == 14 and number == 0):
            sub["count_is_meaningful"] = False
        if size is not None and number:
            first = _pointer(data, ram_base, pointer_value, f"{name} entries", size=number * size)
            sub["entries_overlay_offset"] = first
            for number_index in range(number):
                record_at = first + number_index * size
                raw = data[record_at:record_at + size]
                record = {"index": number_index, "overlay_offset": record_at, "ram_address": ram_base + record_at,
                          "raw_hex": raw.hex(), "sha256": sha256(raw)}
                record.update(decode_record(category, raw))
                sub["records"].append(record)
        elif pointer_value:
            sub["entries_overlay_offset"] = _pointer(data, ram_base, pointer_value, f"{name} entries", allow_null=True)
        sub_tables.append(sub)
    return {"area": area, "overlay_offset": offset, "ram_address": ram_base + offset, "count": count,
            "raw_hex": data[offset:offset + 8].hex(), "sub_tables": sub_tables}


def parse_level_descriptor(data, ram_base, offset):
    clps, table, model, collision, tiles, palette, areas, area_count, camera_flags, scale = _unpack(
        "<2I4HIBBh", data, offset, "LVL_Overlay descriptor")
    raw = data[offset:offset + 0x18]
    area_offset = _pointer(data, ram_base, areas, "area array", size=area_count * 12)
    area_records = []
    for index in range(area_count):
        at = area_offset + index * 12
        table_pointer, bta, minimap = struct.unpack_from("<IIb", data, at)
        area_records.append({"index": index, "overlay_offset": at, "ram_address": ram_base + at,
                             "raw_hex": data[at:at + 12].hex(), "object_table_pointer": table_pointer,
                             "texture_animation_pointer": bta, "minimap_id": minimap})
    return {"overlay_offset": offset, "ram_address": ram_base + offset, "raw_hex": raw.hex(), "sha256": sha256(raw),
            "clps_pointer": clps, "object_table_pointer": table, "model_file_id": model, "collision_file_id": collision,
            "minimap_tiles_file_id": tiles, "minimap_palette_file_id": palette, "areas_pointer": areas,
            "area_count": area_count, "camera_flags": camera_flags, "minimap_scale": scale, "areas": area_records}


def parse_level_overlay(data, ram_base, descriptor_offset):
    """Decode descriptor, CLPS and every object table reachable from it."""
    descriptor = parse_level_descriptor(data, ram_base, descriptor_offset)
    tables = [parse_object_table(data, ram_base, descriptor["object_table_pointer"], -1)]
    for area in descriptor["areas"]:
        if area["object_table_pointer"]:
            tables.append(parse_object_table(data, ram_base, area["object_table_pointer"], area["index"]))
    return {"descriptor": descriptor, "clps": parse_clps(data, ram_base, descriptor["clps_pointer"]),
            "object_tables": tables}


def locate_object_actor_table(data, ram_base, anchors, *, limit=512):
    """Find sObjToActorIdTable (u16 object-id -> actor-id) in a decompressed overlay.

    The address in the public decompilation does not apply to this ROM revision,
    so the table is located by a unique run of ``anchors`` (object id -> actor id
    pairs documented by SM64DSe objectdb.xml) and then accepted only when every
    anchor matches. Entries stop at the first value above 0x1FF.
    """
    ids = sorted(anchors)
    best = []
    current = []
    for object_id in ids:
        current = current + [object_id] if current and object_id == current[-1] + 1 else [object_id]
        if len(current) > len(best):
            best = current
    if len(best) < 4:
        raise FormatError("Actor-table anchors need four consecutive object IDs")
    first = best[0]
    seed = [anchors[object_id] for object_id in best]
    runs = []
    needle = struct.pack(f"<{len(seed)}H", *seed)
    at = data.find(needle)
    while at >= 0:
        base = at - first * 2
        if base >= 0 and base % 2 == 0 and base + limit * 2 <= len(data):
            table = list(struct.unpack_from(f"<{limit}H", data, base))
            if all(table[object_id] == actor for object_id, actor in anchors.items()):
                end = next((index for index, value in enumerate(table) if value > 0x1FF), limit)
                runs.append((base, table[:end]))
        at = data.find(needle, at + 1)
    if len(runs) != 1:
        raise FormatError(f"sObjToActorIdTable located {len(runs)} times; refusing to guess")
    return {"overlay_offset": runs[0][0], "ram_address": ram_base + runs[0][0], "actor_ids": runs[0][1]}


def scan_clps_blocks(data, ram_base):
    """Decode every well-formed 'CLPS' block (stride 8, non-empty) found in an overlay."""
    blocks, at = [], data.find(b"CLPS")
    while at >= 0:
        if at % 4 == 0 and at + 8 <= len(data):
            stride, count = struct.unpack_from("<HH", data, at + 4)
            if stride == 8 and 0 < count < 256 and at + 8 + count * 8 <= len(data):
                block = parse_clps(data, ram_base, ram_base + at)
                blocks.append({"overlay_offset": at, "ram_address": ram_base + at, "count": count,
                               "sha256": sha256(data[at:at + 8 + count * 8]),
                               "entries": [{"index": e["index"], "w0": e["w0"], "w1": e["w1"], "fields": e["fields"]}
                                           for e in block["entries"]]})
        at = data.find(b"CLPS", at + 1)
    return blocks
