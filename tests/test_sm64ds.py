"""Synthetic NitroFS/LZ10/KCL fixtures; optional genuine local-ROM integration."""
import collections
import hashlib
import os
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import sm64ds_level_data as level_data
import sm64ds_mechanisms as mechanisms
import sm64ds_thwomp as thwomp
from import_sm64ds import (OBJECT_REFERENCE, TTC_DESCRIPTOR_FILES, TTC_PATH, FormatError, decompress_lz10,
                           extract_nitrofs, import_original_rom, import_rom, nitrofs_files, parse_ds_kcl)


def kcl_fixture():
    raw = bytearray(56)
    struct.pack_into("<4I", raw, 0, 56, 68, 76, 108)
    struct.pack_into("<I", raw, 16, 0x50000)
    raw.extend(struct.pack("<3i", 0, 0, 0))
    normals = [(0, 1, 0), (0, 0, 1), (1, 0, 0), (3 / math.sqrt(13), 0, 2 / math.sqrt(13))]
    for normal in normals:
        raw.extend(struct.pack("<3h", *(round(v * 1024) for v in normal)))
    raw.extend(struct.pack("<I6H", round(6 / math.sqrt(13) * 65536000), 0, 0, 1, 2, 3, 2))
    raw.extend(bytes(4))
    return bytes(raw)


def lz10_literals(raw, wrapped=True):
    result = bytearray((b"LZ77" if wrapped else b"") + bytes([0x10]) + len(raw).to_bytes(3, "little"))
    for at in range(0, len(raw), 8):
        result.append(0)
        result.extend(raw[at:at + 8])
    return bytes(result)


def rom_fixture(mapping, overlays=()):
    """Synthetic NDS image. ``overlays`` is a sequence of (stored bytes, RAM address, compressed)."""
    tree = {}
    for path, data in mapping.items():
        parts = path.split("/")
        directory = tree
        for component in parts[:-1]:
            directory = directory.setdefault(component, {})
        directory[parts[-1]] = data
    directories = []

    def register(node, parent):
        index = len(directories)
        directories.append((node, parent, {}))
        for name, value in node.items():
            if isinstance(value, dict):
                directories[index][2][name] = register(value, index)
        return index
    register(tree, 0)
    fnt = bytearray(len(directories) * 8)
    contents = [stored for stored, _, _ in overlays]
    for index, (node, parent, children) in enumerate(directories):
        stream_offset, first_file = len(fnt), len(contents)
        for name, value in node.items():
            encoded = name.encode("ascii")
            fnt.append(len(encoded) | (0x80 if isinstance(value, dict) else 0))
            fnt.extend(encoded)
            if isinstance(value, dict):
                fnt.extend(struct.pack("<H", 0xF000 + children[name]))
            else:
                contents.append(value)
        fnt.append(0)
        struct.pack_into("<IHH", fnt, index * 8, stream_offset, first_file,
                         len(directories) if index == 0 else 0xF000 + parent)
    fnt_at = 0x100
    fat_at = (fnt_at + len(fnt) + 31) & ~31
    table_at = (fat_at + len(contents) * 8 + 31) & ~31
    data_at = (table_at + len(overlays) * 32 + 31) & ~31
    rom = bytearray(data_at)
    rom[:12] = b"S.MARIO64DS\0"
    rom[12:16] = b"ASME"
    rom[0x1E] = 1
    struct.pack_into("<4I", rom, 0x40, fnt_at, len(fnt), fat_at, len(contents) * 8)
    struct.pack_into("<2I", rom, 0x50, table_at, len(overlays) * 32)
    rom[fnt_at:fnt_at + len(fnt)] = fnt
    for index, (stored, ram, compressed) in enumerate(overlays):
        struct.pack_into("<8I", rom, table_at + index * 32, index, ram, len(stored), 0, 0, 0, index,
                         len(stored) | (0x01000000 if compressed else 0))
    for index, content in enumerate(contents):
        start = len(rom)
        rom.extend(content)
        struct.pack_into("<2I", rom, fat_at + index * 8, start, len(rom))
    return bytes(rom)


class DsFormatTests(unittest.TestCase):
    def test_nested_nitrofs_names_file_ids_and_original_bytes(self):
        rom = rom_fixture({TTC_PATH: b"collision", "root.bin": b"ROOT"})
        files = nitrofs_files(rom)
        self.assertEqual(set(files), {TTC_PATH, "root.bin"})
        for path, expected in [(TTC_PATH, b"collision"), ("root.bin", b"ROOT")]:
            entry = files[path]
            self.assertEqual(rom[entry.offset:entry.offset + entry.size], expected)
        self.assertEqual(files["root.bin"].file_id, 0)
        self.assertEqual(files[TTC_PATH].file_id, 1)

    def test_nitrofs_malformed_tables_and_unsafe_path(self):
        rom = bytearray(rom_fixture({TTC_PATH: b"collision"}))
        struct.pack_into("<I", rom, 0x40, 0xFFFFFF)
        unsafe = rom_fixture({"bad:name": b"data"})
        for data in [b"short", bytes(rom), unsafe]:
            with self.subTest(length=len(data)), self.assertRaises(FormatError):
                nitrofs_files(data)

    def test_lz10_literals_wrapper_and_overlapping_window(self):
        for data in [b"", b"A", bytes(range(255))]:
            self.assertEqual(decompress_lz10(lz10_literals(data)), data)
            self.assertEqual(decompress_lz10(lz10_literals(data, wrapped=False)), data)
        compressed = b"\x10\x08\0\0\x20AB\x30\x01"
        self.assertEqual(decompress_lz10(compressed), b"ABABABAB")
        self.assertEqual(decompress_lz10(b"uncompressed"), b"uncompressed")
        for data in [b"LZ77", b"LZ77\x11\0\0\0", b"\x10\x03\0\0\x80\0\0"]:
            with self.subTest(data=data), self.assertRaises(FormatError):
                decompress_lz10(data)
        with self.assertRaises(FormatError):
            decompress_lz10(lz10_literals(b"123"), max_output_size=2)

    def test_fixed_point_kcl_triangle_and_surface_index(self):
        mesh = parse_ds_kcl(lz10_literals(kcl_fixture()), scale=1)
        self.assertEqual(mesh["triangles"], [[0, 1, 2]])
        self.assertEqual(mesh["surfaces"], ["SM64DS_CLPS_2"])
        expected = [[0, 0, 0], [0, 0, 3], [2, 0, 0]]
        for point, target in zip(mesh["vertices"], expected):
            for actual, value in zip(point, target):
                self.assertAlmostEqual(actual, value, delta=.005)
        self.assertFalse(mesh["metadata"]["clps_semantics_resolved"])
        invalid = bytearray(kcl_fixture())
        struct.pack_into("<H", invalid, 96, 99)
        with self.assertRaises(FormatError):
            parse_ds_kcl(invalid)

    def test_kcl_with_two_bytes_of_padding_after_the_normals_parses(self):
        base = kcl_fixture()
        padded = bytearray(base[:92] + bytes(2) + base[92:])
        struct.pack_into("<4I", padded, 0, 56, 68, 78, 110)
        mesh = parse_ds_kcl(bytes(padded), scale=1)
        self.assertEqual(mesh["triangles"], [[0, 1, 2]])
        invalid = bytearray(base[:92] + bytes(3) + base[92:])
        struct.pack_into("<4I", invalid, 0, 56, 68, 79, 111)
        with self.assertRaises(FormatError):
            parse_ds_kcl(bytes(invalid), scale=1)

    def test_degenerate_prisms_can_be_skipped_and_are_counted(self):
        base = kcl_fixture()
        broken_prism = struct.pack("<I6H", 0, 0, 0, 1, 2, 3, 2)  # zero length
        raw = bytearray(base[:108] + broken_prism + base[108:])
        struct.pack_into("<4I", raw, 0, 56, 68, 76, 124)
        with self.assertRaises(FormatError):
            parse_ds_kcl(bytes(raw), scale=1)
        mesh = parse_ds_kcl(bytes(raw), scale=1, skip_degenerate=True)
        self.assertEqual(len(mesh["triangles"]), 1)
        self.assertEqual(mesh["metadata"]["skipped_degenerate_prisms"], 1)
        self.assertNotIn("skipped_degenerate_prisms", parse_ds_kcl(base, scale=1)["metadata"])
    def test_import_and_extraction_leave_rom_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rom_path = directory / "synthetic.nds"
            raw = rom_fixture({TTC_PATH: lz10_literals(kcl_fixture()), "root.bin": b"ROOT"})
            rom_path.write_bytes(raw)
            level, rom, files = import_rom(rom_path)
            self.assertEqual(level["provenance"]["source_rom"]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertFalse(level["metadata"]["original_spawn"])
            self.assertFalse(level["metadata"]["original_entities"])
            manifest = extract_nitrofs(rom, files, directory / "assets", all_files=True)
            self.assertEqual(len(manifest), 2)
            self.assertEqual((directory / "assets/root.bin").read_bytes(), b"ROOT")
            self.assertEqual(rom_path.read_bytes(), raw)
            self.assertEqual(len(extract_nitrofs(rom, files, directory / "assets", all_files=True)), 2)

    def test_cli_no_overwrite_and_no_input_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rom_path, output = directory / "synthetic.nds", directory / "level.json"
            raw = rom_fixture({TTC_PATH: kcl_fixture()})
            rom_path.write_bytes(raw)
            cmd = [sys.executable, str(ROOT / "tools/import_sm64ds.py"), "--rom", str(rom_path), "--output", str(output)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("genuine", result.stdout)
            self.assertEqual(len(json.loads(output.read_text(encoding="utf8"))["meshes"][0]["triangles"]), 1)
            before = output.read_bytes()
            refused = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(refused.returncode, 2)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(rom_path.read_bytes(), raw)
            attempted_rom_overwrite = subprocess.run(
                [sys.executable, str(ROOT / "tools/import_sm64ds.py"), "--rom", str(rom_path),
                 "--output", str(rom_path), "--force"], capture_output=True, text=True)
            self.assertEqual(attempted_rom_overwrite.returncode, 2)
            self.assertEqual(rom_path.read_bytes(), raw)


def blz_encode(prefix, body):
    """Tiny greedy encoder for the ARM9 backward LZ ('BLZ') used by overlays (test fixture only)."""
    items, position = [], len(body) - 1  # (literal,) or (length, distance), emitted from the end
    while position >= 0:
        best = (0, 0)
        for distance in range(3, 4099):
            length = 0
            while (length < 18 and position - length >= 0 and position - length + distance < len(body)
                   and body[position - length] == body[position - length + distance]):
                length += 1
            if length > best[0]:
                best = (length, distance)
        if best[0] >= 3:
            items.append(best)
            position -= best[0]
        else:
            items.append((body[position],))
            position -= 1
    reading = bytearray()
    for start in range(0, len(items), 8):
        group = items[start:start + 8]
        reading.append(sum(0x80 >> bit for bit, item in enumerate(group) if len(item) == 2))
        for item in group:
            if len(item) == 2:
                token = (item[0] - 3) << 12 | (item[1] - 3)
                reading.extend([token >> 8, token & 0xFF])
            else:
                reading.append(item[0])
    stream = bytes(reversed(reading))
    size = len(prefix) + len(stream) + 8
    if len(prefix) + len(body) <= size:
        raise ValueError("fixture is not compressible")
    footer = struct.pack("<2I", 8 << 24 | (len(stream) + 8), len(prefix) + len(body) - size)
    return bytes(prefix) + stream + footer


RAM_ZERO, RAM_LEVEL, RAM_ACTORS, RAM_MECH35, RAM_MECH65 = 0x02000000, 0x02100000, 0x02200000, 0x02300000, 0x02400000
DESCRIPTOR_AT, CLPS_AT, GLOBAL_AT, AREAS_AT, AREA_TABLE_AT = 0x40, 0x80, 0x100, 0x180, 0x1C0
MECH_CLPS_AT = 0x380
MECH_KCL = "data/special_obj/ct_mecha_obj01/ct_mecha_obj01.kcl"
DECOMP_BASE_35, DECOMP_BASE_65 = 0x21111A0, 0x2115EE0


def internal_table_overlay(paths_at):
    """Overlay 0 fixture: 1010 pointers to paths; ``paths_at`` maps table index -> path."""
    count = 1010
    names = {index: paths_at.get(index, f"x/f{index:04d}.bin") for index in range(count)}
    table_at, strings_at = 16, 16 + 4 * count
    blob, pointers = bytearray(), []
    for index in range(count):
        pointers.append(RAM_ZERO + strings_at + len(blob))
        blob.extend(names[index].encode("ascii") + b"\0")
    return bytes(16) + struct.pack(f"<{count}I", *pointers) + bytes(blob), table_at


def actor_table_overlay():
    table = [0] * 512
    for object_id, values in OBJECT_REFERENCE.items():
        table[object_id] = values[0]
    return (bytes(64) + struct.pack("<512H", *table) + bytes(16)
            + struct.pack("<3i", 42 << 12, 52 << 12, 69 << 12))


def mechanism_overlay_35(*, stopped_entry=0, anchors=True):
    """Synthetic overlay 35 look-alike: RTTI anchors and mecha10/11 tables at their decompilation offsets."""
    data = bytearray(0x1C00)
    if anchors:
        for text, address in mechanisms.OVERLAY_ANCHORS["ov035"]:
            data[address - DECOMP_BASE_35:address - DECOMP_BASE_35 + len(text)] = text
    struct.pack_into("<2h", data, 0x2111EF0 - DECOMP_BASE_35, -1092, -3276)
    struct.pack_into("<8h", data, 0x2111EF4 - DECOMP_BASE_35, 20, 5, 5, stopped_entry, 20, 5, 5, 0)
    struct.pack_into("<4h", data, 0x2112B80 - DECOMP_BASE_35, 200, 600, 200, 0)
    return bytes(data)


def mechanism_overlay_65(*, anchors=True):
    data = bytearray(0x7700)
    if anchors:
        for text, address in mechanisms.OVERLAY_ANCHORS["ov065"]:
            data[address - DECOMP_BASE_65:address - DECOMP_BASE_65 + len(text)] = text

    def put(address, fmt, *values):
        struct.pack_into(fmt, data, address - DECOMP_BASE_65, *values)
    put(0x211C0B0, "<4h", 13, 22, 13, 0)
    put(0x211C0B8, "<4i", 4096, 8192, 0, 0)
    put(0x211C0C8, "<4h", 55, 30, 55, 0)
    put(0x211D334, "<2h", 200, 400)
    put(0x211D520, "<4i", 24576, 40960, 24576, 0)
    put(0x211CFA4, "<4B", 120, 40, 0, 0)
    put(0x211CFA8, "<2h", 16384, 21845)
    put(0x211CFD8, "<I", RAM_LEVEL + MECH_CLPS_AT)
    return bytes(data)


STANDARD_RECORDS = [  # (object id, position, rotation, param)
    (37, (100, -200, 300), (0, 0, 0), 0x11),         # 0 permanent yellow coin
    (38, (-100, -200, 300), (0, 0, 0), 0x61),        # 1 red coin, star filter 6
    (86, (500, 600, -700), (0, 8192, 0), 0xFF3C),    # 2 CT_MECHA01
    (38, (-100, -200, 600), (0, 0, 0), 0x61),        # 3 red coin
    (305, (1000, 0, 1000), (0, 0, 0), 0x0A01),       # 4 blue-coin switch, event 1, 100 frames
    (39, (1100, 0, 1000), (0, 0, 0), 0x11),          # 5 blue coin, event 1
    (44, (0, 0, 2000), (0, 0, 0), 0x1E02),           # 6 star switch, star id 2
    (31, (-500, 0, 500), (0, 0, 0), 0x0300),         # 7 ! block with 3 coins
    (15, (300, 0, -300), (0, 0, 0), 0xFFFF),         # 8 goomba
    (19, (400, 0, -300), (0, 0, 0), 0),              # 9 bob-omb
    (66, (500, 0, -300), (0, 0, 0), 0xFFFF),         # 10 thwomp
]
SIMPLE_SEVEN = [(61 | 0x67 << 9, (642, 1450, 1832)), (62 | 0x17 << 9, (1100, 8400, 700)), (62 | 0x17 << 9, (1400, 6000, 0))]
SIMPLE_ALL = [(63 | 0x62 << 9, (-1810, 130, -870)), (63 | 6 << 9, (1700, -4660, 700)), (61 | 5 << 9, (-1060, 2230, -855))]
STANDARD_SIX = [(37, (7, 8, 9), (0, 0, 0), 0x01)]  # coin only for star 6


def level_overlay_fixture(ids, *, clps_count=4, clps_magic=b"CLPS", extra_descriptor=False):
    data = bytearray(0x500)

    def put(at, fmt, *values):
        struct.pack_into(fmt, data, at, *values)
    put(DESCRIPTOR_AT, "<2I4HIBBh", RAM_LEVEL + CLPS_AT, RAM_LEVEL + GLOBAL_AT, *ids, RAM_LEVEL + AREAS_AT, 1, 0, 600)
    data[CLPS_AT:CLPS_AT + 8] = clps_magic + struct.pack("<HH", 8, clps_count)
    for index in range(clps_count):
        put(CLPS_AT + 8 + index * 8, "<2I", 0x00230000 | index, 0xFF)
    put(GLOBAL_AT, "<HHI", 1, 0, RAM_LEVEL + 0x108)
    put(0x108, "<BBHI", 1, 1, 0, RAM_LEVEL + 0x110)  # entrance, filter 0
    put(0x110, "<H6hH", 0, 1470, -3010, 128, 0, -25486, 0, 0x528)
    put(AREAS_AT, "<IIb", RAM_LEVEL + AREA_TABLE_AT, 0, 0)
    put(AREA_TABLE_AT, "<HHI", 4, 0, RAM_LEVEL + 0x1C8)
    put(0x1C8, "<BBHI", 0, len(STANDARD_RECORDS), 0, RAM_LEVEL + 0x200)        # standard, all stars
    put(0x1D0, "<BBHI", 5 | 7 << 5, len(SIMPLE_SEVEN), 0, RAM_LEVEL + 0x300)  # simple, star filter 7
    put(0x1D8, "<BBHI", 0 | 6 << 5, len(STANDARD_SIX), 0, RAM_LEVEL + 0x340)  # standard, star filter 6
    put(0x1E0, "<BBHI", 5, len(SIMPLE_ALL), 0, RAM_LEVEL + 0x360)             # simple, all stars
    for index, (object_id, position, rotation, param) in enumerate(STANDARD_RECORDS):
        put(0x200 + index * 16, "<H6hH", object_id, *position, *rotation, param)
    for index, (word, position) in enumerate(SIMPLE_SEVEN):
        put(0x300 + index * 8, "<H3h", word, *position)
    for index, (object_id, position, rotation, param) in enumerate(STANDARD_SIX):
        put(0x340 + index * 16, "<H6hH", object_id, *position, *rotation, param)
    for index, (word, position) in enumerate(SIMPLE_ALL):
        put(0x360 + index * 8, "<H3h", word, *position)
    put(MECH_CLPS_AT, "<4sHH6I", b"CLPS", 8, 3, 0, 0xFF, 0, 0xFF, 0x3000, 0xFF)
    if extra_descriptor:
        data[0x480:0x498] = data[DESCRIPTOR_AT:DESCRIPTOR_AT + 0x18]
    return bytes(data)


def ttc_synthetic_rom(*, compress_level=True, mechanism_35=None, **level_options):
    thwomp_kcl = bytearray(kcl_fixture())
    struct.pack_into("<H", thwomp_kcl, 106, 0)
    table_overlay, _ = internal_table_overlay({5: TTC_DESCRIPTOR_FILES[0], 6: TTC_DESCRIPTOR_FILES[1],
                                               7: TTC_DESCRIPTOR_FILES[2], 8: TTC_DESCRIPTOR_FILES[3], 9: MECH_KCL,
                                               0x2f4: thwomp.BMD, 0x2f5: thwomp.BTP, 0x2f6: thwomp.KCL})
    level = level_overlay_fixture([5, 6, 7, 8], **level_options)
    level_stored = blz_encode(level[:0x20], level[0x20:]) if compress_level else level
    mapping = {TTC_DESCRIPTOR_FILES[0]: b"BMD", TTC_PATH: lz10_literals(kcl_fixture()),
               TTC_DESCRIPTOR_FILES[2]: b"ICG", TTC_DESCRIPTOR_FILES[3]: b"ICL", MECH_KCL: lz10_literals(kcl_fixture()),
               thwomp.BMD: b"BMD", thwomp.KCL: lz10_literals(thwomp_kcl),
               thwomp.BTP: struct.pack("<H", 5) + bytes(34)}
    overlays = [(table_overlay, RAM_ZERO, False), (level_stored, RAM_LEVEL, compress_level),
                (actor_table_overlay(), RAM_ACTORS, False),
                (mechanism_35 if mechanism_35 is not None else mechanism_overlay_35(), RAM_MECH35, False),
                (mechanism_overlay_65(), RAM_MECH65, False),
                (b"7daDsn_c\0" + struct.pack("<3I3x4sHH4I", 0x2f4, 0x2f5, 0x2f6, b"CLPS", 8, 2,
                                            0x1000, 0xFF, 0, 0xFF), 0x02130000, False)]
    return rom_fixture(mapping, overlays), level


class OverlayDecodingTests(unittest.TestCase):
    def test_blz_round_trip_with_back_references_and_raw_prefix(self):
        body = b"clock gear " * 24 + bytes(range(40)) + bytes(90)
        stored = blz_encode(b"PREFIX", body)
        self.assertLess(len(stored), len(body) + 6)
        self.assertEqual(level_data.decompress_blz(stored), b"PREFIX" + body)
        stored_only = b"data" + struct.pack("<2I", 8 << 24 | 12, 0)  # extra length 0: stored data
        self.assertEqual(level_data.decompress_blz(stored_only), stored_only)

    def test_blz_rejects_malformed_streams(self):
        stored = bytearray(blz_encode(b"", b"A" * 64))
        cases = {"short": b"1234", "header": stored[:-8] + struct.pack("<2I", 4 << 24 | len(stored), 8),
                 "encoded": stored[:-8] + struct.pack("<2I", 8 << 24 | (len(stored) + 9), 64),
                 "truncated": bytes(stored[:2]) + stored[-8:]}
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(FormatError):
                level_data.decompress_blz(data)
        with self.assertRaises(FormatError):
            level_data.decompress_blz(bytes(stored), max_output_size=16)

    def test_overlay_table_and_fat_validation(self):
        rom = ttc_synthetic_rom()[0]
        overlays = level_data.parse_overlay_table(rom)
        self.assertEqual([o.overlay_id for o in overlays], [0, 1, 2, 3, 4, 5])
        self.assertEqual([o.compressed for o in overlays], [False, True, False, False, False, False])
        stored, decoded = level_data.overlay_bytes(rom, overlays[1])
        self.assertNotEqual(stored, decoded)
        self.assertEqual(decoded, ttc_synthetic_rom()[1])
        broken = bytearray(rom)
        struct.pack_into("<I", broken, level_data.OVERLAY_TABLE_HEADER_OFFSET + 4, 33)
        with self.assertRaises(FormatError):
            level_data.parse_overlay_table(bytes(broken))
        wrong_id = bytearray(rom)
        table_at = struct.unpack_from("<I", rom, 0x50)[0]
        struct.pack_into("<I", wrong_id, table_at + 32, 9)
        with self.assertRaises(FormatError):
            level_data.parse_overlay_table(bytes(wrong_id))

    def test_internal_file_table_is_found_by_pointer_run_not_offset(self):
        data, offset = internal_table_overlay({5: "a/b.kcl"})
        found = level_data.find_internal_file_table(data, RAM_ZERO)
        self.assertEqual(found["offset"], offset)
        self.assertEqual(found["paths"][5], "a/b.kcl")
        self.assertEqual(len(found["paths"]), 1010)
        with self.assertRaises(FormatError):
            level_data.find_internal_file_table(bytes(4000), RAM_ZERO)

    def test_actor_table_needs_every_documented_anchor(self):
        anchors = {object_id: values[0] for object_id, values in OBJECT_REFERENCE.items()}
        data = actor_table_overlay()
        found = level_data.locate_object_actor_table(data, RAM_ACTORS, anchors)
        self.assertEqual(found["overlay_offset"], 64)
        self.assertEqual(found["actor_ids"][37], 288)
        broken = bytearray(data)
        struct.pack_into("<H", broken, 64 + 38 * 2, 1)
        with self.assertRaises(FormatError):
            level_data.locate_object_actor_table(bytes(broken), RAM_ACTORS, anchors)
        with self.assertRaises(FormatError):
            level_data.locate_object_actor_table(data, RAM_ACTORS, {1: 1, 5: 5})

    def test_descriptor_search_requires_four_ids_clps_magic_and_valid_pointers(self):
        data = level_overlay_fixture([5, 6, 7, 8])
        self.assertEqual(level_data.find_level_descriptor(data, RAM_LEVEL, [5, 6, 7, 8]), [DESCRIPTOR_AT])
        self.assertEqual(level_data.find_level_descriptor(data, RAM_LEVEL, [5, 6, 7, 9]), [])
        self.assertEqual(level_data.find_level_descriptor(level_overlay_fixture([5, 6, 7, 8], clps_magic=b"CLPX"),
                                                          RAM_LEVEL, [5, 6, 7, 8]), [])
        self.assertEqual(level_data.find_level_descriptor(data, RAM_LEVEL + 0x10000, [5, 6, 7, 8]), [])
        self.assertEqual(len(level_data.find_level_descriptor(level_overlay_fixture([5, 6, 7, 8], extra_descriptor=True),
                                                              RAM_LEVEL, [5, 6, 7, 8])), 2)

    def test_object_tables_keep_filters_offsets_hashes_and_raw_bytes(self):
        data = level_overlay_fixture([5, 6, 7, 8])
        parsed = level_data.parse_level_overlay(data, RAM_LEVEL, DESCRIPTOR_AT)
        descriptor = parsed["descriptor"]
        self.assertEqual((descriptor["model_file_id"], descriptor["collision_file_id"]), (5, 6))
        self.assertEqual(descriptor["minimap_scale"], 600)
        self.assertEqual(descriptor["raw_hex"], data[DESCRIPTOR_AT:DESCRIPTOR_AT + 0x18].hex())
        global_table, area_table = parsed["object_tables"]
        self.assertEqual((global_table["area"], area_table["area"]), (-1, 0))
        standard, simple, layer_six, simple_all = area_table["sub_tables"]
        self.assertEqual([t["star_filter"] for t in (standard, simple, layer_six, simple_all)], [0, 7, 6, 0])
        self.assertEqual([standard["category_name"], simple["category_name"]], ["standard", "simple"])
        record = standard["records"][2]
        self.assertEqual((record["object_id"], record["position"], record["param"]), (86, [500, 600, -700], 0xFF3C))
        self.assertAlmostEqual(record["rotation_degrees"][1], 45.0)
        self.assertEqual(record["raw_hex"], data[0x220:0x230].hex())
        self.assertEqual(record["sha256"], hashlib.sha256(data[0x220:0x230]).hexdigest())
        self.assertEqual(record["ram_address"], RAM_LEVEL + 0x220)
        star = simple["records"][0]
        self.assertEqual((star["object_id"], star["param"], star["position"]), (61, 0x67, [642, 1450, 1832]))
        marker = simple_all["records"][0]
        self.assertEqual((marker["object_id"], marker["param"]), (63, 0x62))
        entrance = global_table["sub_tables"][0]["records"][0]
        self.assertEqual((entrance["position"], entrance["rotation_raw"][1], entrance["param"]), ([1470, -3010, 128], -25486, 0x528))
        clps = parsed["clps"]
        self.assertEqual((clps["count"], clps["stride"]), (4, 8))
        self.assertEqual(clps["entries"][3]["fields"]["sound_type"], 3)
        self.assertEqual(clps["entries"][0]["fields"]["surface_type"], 4)
        self.assertTrue(clps["entries"][0]["fields"]["path_id_none"])

    def test_object_table_pointer_and_clps_errors(self):
        data = bytearray(level_overlay_fixture([5, 6, 7, 8]))
        for name, at, value in (("sub-table array", GLOBAL_AT + 4, RAM_LEVEL + 0x3FF0),
                                ("entries", 0x1C8 + 4, RAM_LEVEL + 0x4F8)):
            broken = bytearray(data)
            struct.pack_into("<I", broken, at, value)
            with self.subTest(name), self.assertRaises(FormatError):
                level_data.parse_level_overlay(bytes(broken), RAM_LEVEL, DESCRIPTOR_AT)
        bad_stride = bytearray(data)
        struct.pack_into("<H", bad_stride, CLPS_AT + 4, 12)
        with self.assertRaises(FormatError):
            level_data.parse_level_overlay(bytes(bad_stride), RAM_LEVEL, DESCRIPTOR_AT)


class MechanismTests(unittest.TestCase):
    def overlays(self, **options):
        return {35: mechanism_overlay_35(**options.get("m35", {})), 65: mechanism_overlay_65(**options.get("m65", {}))}

    def test_tables_are_located_by_rtti_anchors_and_validated(self):
        tables, meta, bases = mechanisms.read_tables(self.overlays())
        self.assertEqual(tables["gear_speed"], [200, 400])
        self.assertEqual(tables["cog_step"], [-1092, -3276])
        self.assertEqual(tables["elevator_speed"], [24576, 40960, 24576, 0])
        self.assertEqual(tables["block_wait"], [120, 40, 0, 0])
        self.assertEqual(bases["ov035"], {"overlay_id": 35, "decompilation_base": DECOMP_BASE_35})
        self.assertEqual(bases["ov065"]["decompilation_base"], DECOMP_BASE_65)
        self.assertEqual(meta["gear_speed"]["overlay_offset"], 0x211D334 - DECOMP_BASE_65)

    def test_wrong_overlay_anchor_stopped_entry_or_duplicate_are_refused(self):
        with self.assertRaises(FormatError):
            mechanisms.read_tables(self.overlays(m35={"anchors": False}))
        with self.assertRaises(FormatError):
            mechanisms.read_tables(self.overlays(m35={"stopped_entry": 7}))
        duplicated = self.overlays()
        duplicated[99] = duplicated[65]
        with self.assertRaises(FormatError):
            mechanisms.read_tables(duplicated)
        shifted = bytearray(mechanism_overlay_65())
        shifted[0x61D0 + 6] = 9  # pendulum stopped entry becomes non-zero
        with self.assertRaises(FormatError):
            mechanisms.read_tables({35: mechanism_overlay_35(), 65: bytes(shifted)})

    def test_state_machine_simulations_match_the_rom_values(self):
        self.assertEqual(mechanisms.simulate_pendulum(13), (6812, 128))
        self.assertEqual(mechanisms.simulate_pendulum(22), (6500, 96))
        self.assertEqual(mechanisms.simulate_cog_ticks(-1092, 20), (-1092 / 25, 25))
        self.assertEqual(mechanisms.simulate_cog_ticks(-1092, 5)[1], 10)
        self.assertEqual(mechanisms.simulate_rotate_block(16384, 120), 158)
        self.assertEqual(mechanisms.simulate_rotate_block(16384, 40), 78)
        series, cycle = mechanisms.simulate_bar(55)
        self.assertEqual((cycle, min(series), max(series)), (184, -195998, 1674256))
        self.assertEqual(mechanisms._approach(0, 500, 200), (200, False))
        self.assertEqual(mechanisms._approach(400, 500, 200), (500, True))
        counter = mechanisms._Counter(2)
        self.assertEqual([counter.dec() for _ in range(4)], [1, 0, 0, 0])

    def test_motion_exact_values_and_declared_approximations(self):
        tables = mechanisms.read_tables(self.overlays())[0]
        record = {"rotation_raw": [0, 8192, 0], "param": 0x3C}
        gear = mechanisms.motion_for("CT_MECHA06", 0, record, tables, 10)
        self.assertAlmostEqual(gear[1]["speed"], 200 * math.tau / 65536 * 30)
        self.assertEqual(gear[4]["fidelity"], "exact")
        self.assertIsNone(mechanisms.motion_for("CT_MECHA06", 3, record, tables, 10)[1])
        belt = mechanisms.motion_for("CT_MECHA04L", 1, record, tables, 10)
        self.assertAlmostEqual(belt[2][0], 8192 * 4 / 4096 * 30 * math.sin(math.pi / 4) * 10 / 1000)
        lift = mechanisms.motion_for("CT_MECHA09", 0, record, tables, 10)[1]
        self.assertAlmostEqual(lift["path"][1][1], 60 * 0xA000 / 4096 / 100)
        self.assertAlmostEqual(lift["path_speed"], 1.8)
        self.assertFalse(lift["path_loop"])
        spin = mechanisms.motion_for("CT_MECHA11", 1, record, tables, 10)
        self.assertAlmostEqual(spin[1]["speed"], 600 * math.tau / 65536 * 30)
        self.assertAlmostEqual(spin[1]["axis"][0], math.cos(math.pi / 4))
        for name, setting in (("CT_MECHA01", 0), ("CT_MECHA03", 0), ("CT_MECHA05", 1), ("CT_MECHA10", 0)):
            info = mechanisms.motion_for(name, setting, record, tables, 10)[4]
            self.assertEqual(info["fidelity"], "reference_approximation", name)
            self.assertIn("adapter", info)
        stopped_pendulum = mechanisms.motion_for("CT_MECHA03", 3, record, tables, 10)
        self.assertIsNone(stopped_pendulum[1])
        self.assertAlmostEqual(stopped_pendulum[0][2], 0x1964 * math.tau / 65536)
        extended = mechanisms.motion_for("CT_MECHA05", 3, record, tables, 10)
        self.assertAlmostEqual(math.hypot(extended[3][0], extended[3][2]), 0xFA000 / 4096 / 100)
        with self.assertRaises(FormatError):
            mechanisms.motion_for("CT_MECHA99", 0, record, tables, 10)

    def test_random_clock_uses_the_source_state_machine_of_every_actor(self):
        tables = mechanisms.read_tables(self.overlays())[0]
        record = {"rotation_raw": [0, 0, 0], "param": 0}
        seen = set()
        for name in mechanisms.ASSET_FOLDERS:
            with self.subTest(name=name):
                rotation, motion, surface, offset, info = mechanisms.motion_for(name, 2, record, tables, 10)
                spec = motion["ds_clock"]
                self.assertEqual((spec["clock"], info["fidelity"]), ("random", "source_state_machine"))
                self.assertAlmostEqual(spec["unit_scale"], 0.01)
                self.assertEqual(motion["speed"], 0.0)
                self.assertEqual(surface, [0.0, 0.0, 0.0])
                seen.add(spec["actor"])
        self.assertEqual(seen, set(mechanisms.SOURCE_ACTORS.values()))
        with self.assertRaises(FormatError):
            mechanisms.motion_for("CT_MECHA99", 2, record, tables, 10)

    def test_approximated_actors_follow_the_source_on_the_fixed_clocks_and_the_exact_ones_stay(self):
        tables = mechanisms.read_tables(self.overlays())[0]
        record = {"rotation_raw": [0, 0, 0], "param": 0}
        for setting in (0, 1):
            for name in ("CT_MECHA10", "CT_MECHA01", "CT_MECHA03", "CT_MECHA05"):
                with self.subTest(name=name, setting=setting):
                    motion = mechanisms.motion_for(name, setting, record, tables, 10, source_actors="approximated")[1]
                    self.assertIn("ds_clock", motion)
            for name in ("CT_MECHA06", "CT_MECHA11", "CT_MECHA09", "CT_MECHA04L"):
                with self.subTest(name=name, setting=setting):
                    plain = mechanisms.motion_for(name, setting, record, tables, 10)
                    chosen = mechanisms.motion_for(name, setting, record, tables, 10, source_actors="approximated")
                    self.assertEqual(plain, chosen)
        # The stopped clock was exact already and the random one always follows the source.
        for name in ("CT_MECHA10", "CT_MECHA01"):
            self.assertEqual(mechanisms.motion_for(name, 3, record, tables, 10),
                             mechanisms.motion_for(name, 3, record, tables, 10, source_actors="approximated"))

    def test_source_state_machines_take_the_rom_table_values_of_each_setting(self):
        tables = mechanisms.read_tables(self.overlays())[0]
        record = {"rotation_raw": [0, 0, 0], "param": 0}
        for setting, speed in ((0, 200), (1, 400)):
            spec = mechanisms.motion_for("CT_MECHA06", setting, record, tables, 10, source_actors=True)[1]["ds_clock"]
            self.assertEqual(spec["speed"], speed)
        hand = mechanisms.motion_for("CT_MECHA10", 0, record, tables, 10, source_actors=True)[1]["ds_clock"]
        self.assertEqual((hand["step"], hand["wait"]), (-1092, 20))
        plunger = mechanisms.motion_for("CT_MECHA05", 1, record, tables, 10, source_actors=True)[1]["ds_clock"]
        self.assertEqual((plunger["wait"], plunger["travel"]), (30, 0xFA000))
        belt = mechanisms.motion_for("CT_MECHA04L", 2, record, tables, 10)[1]["ds_clock"]
        self.assertEqual(belt["speed"], 0)
        # The fixed clocks keep their adapters unless the source actors are asked for.
        self.assertNotIn("ds_clock", mechanisms.motion_for("CT_MECHA06", 0, record, tables, 10)[1])

    def test_sampled_hand_preserves_initial_dwell_and_step(self):
        tables = mechanisms.read_tables(self.overlays())[0]
        record = {"rotation_raw": [0, 0, 0], "param": 0}
        _, motion, _, _, info = mechanisms.motion_for(
            "CT_MECHA10", 0, record, tables, 10, sampled_hand=True
        )
        samples = motion["sampled_rotation"]
        self.assertEqual(samples["cycle_start"], 20)
        self.assertEqual(len(samples["angles"]), 45)
        self.assertEqual(samples["angles"][:21], [0.0] * 21)
        self.assertAlmostEqual(samples["angles"][21], mechanisms.angle_radians(-200))
        self.assertAlmostEqual(samples["angles"][-1], mechanisms.angle_radians(-1092))
        self.assertAlmostEqual(samples["cycle_advance"], mechanisms.angle_radians(-1092))
        self.assertEqual(info["fidelity"], "source_frame_adapter")
        parked = mechanisms.motion_for(
            "CT_MECHA10", 3, record, tables, 10, sampled_hand=True
        )
        self.assertIsNone(parked[1])


class OriginalImportTests(unittest.TestCase):
    def import_synthetic(self, *, floor_classes=False, **options):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ttc.nds"
            raw, overlay = ttc_synthetic_rom(**options)
            path.write_bytes(raw)
            level, _, _ = import_original_rom(path, scale=10, floor_classes=floor_classes)
            self.assertEqual(path.read_bytes(), raw)
        return level, raw, overlay

    def test_random_clock_adds_variants_and_source_mechanisms_without_changing_the_others(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ttc.nds"
            path.write_bytes(ttc_synthetic_rom()[0])
            plain, _, _ = import_original_rom(path, scale=10)
            random, _, _ = import_original_rom(path, scale=10, random_clock=True)
        plain_ids = {v["id"] for v in plain["variants"]}
        random_ids = {v["id"] for v in random["variants"]}
        stars = {f"star_{n}_random" for n in range(1, 8)}
        stars |= {"hundred_coins_" + name for name in stars}
        self.assertEqual(random_ids - plain_ids, stars)
        self.assertFalse(any(v.endswith("_random") for v in plain_ids))
        fixed = lambda level: [m for m in level["meshes"] if not m["id"].endswith("_random")]
        self.assertEqual(len(fixed(random)), len(plain["meshes"]))
        for mesh in random["meshes"]:
            if mesh["id"].endswith("_random"):
                self.assertEqual(mesh["motion"]["ds_clock"]["clock"], "random")
                self.assertEqual(set(mesh["variants"]), stars)
            else:
                self.assertNotIn("ds_clock", mesh.get("motion", {}))

    def test_the_game_body_brings_depths_scales_and_the_games_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ttc.nds"
            path.write_bytes(ttc_synthetic_rom()[0])
            plain, _, _ = import_original_rom(path, scale=10, source_actors="all", floor_classes=True)
            level, _, _ = import_original_rom(path, scale=10, game_body=True)
        self.assertEqual({key: level["player_physics"][key] for key in ("ds_motion", "ds_body", "ds_pad", "ds_attack")},
                         {"ds_motion": True, "ds_body": True, "ds_pad": True, "ds_attack": True})
        self.assertTrue(level["ds_measured_clock"])
        for before, mesh in zip(plain["meshes"], level["meshes"], strict=True):
            name = mesh.get("source", {}).get("internal_name")
            small = name == "DOSUN" or mechanisms.KCL_SCALE.get(name, 1.0) != 1.0
            # Five units in the file's header.
            self.assertAlmostEqual(mesh["ds_depth"], 0.05 * (0x199 / 0x1000 if small else 1), places=6)
            self.assertEqual(mesh.get("ds_scale"), 0x199 if small and "motion" in mesh else None)
            if mesh.get("motion", {}).get("ds_clock", {}).get("actor") == "hand":
                turned = round(mesh["rotation"][1] / math.tau * 65536)
                self.assertEqual(mesh["motion"]["ds_clock"].pop("start", 0), turned)
            for key in ("ds_depth", "ds_scale"):
                mesh.pop(key, None)
            self.assertEqual(mesh, before)

    def test_star_switch_high_byte_and_defaults_reach_the_imported_star(self):
        for raw, frames in ((0, 400), (255, 400), (30, 300), (254, 2540)):
            records = list(STANDARD_RECORDS)
            records[6] = (*records[6][:3], raw << 8 | 2)
            with self.subTest(raw=raw), patch.object(sys.modules[__name__], "STANDARD_RECORDS", records):
                level, _, _ = self.import_synthetic()
                star = next(c for c in level["collectibles"] if c["id"] == "ds_ttc_star_2_a0_t3_000")
                self.assertEqual(star["spawn"]["lifetime_steps"], frames)
                self.assertEqual(level["switches"][1]["source"]["nominal_lifetime_frames"], frames)

    def test_spawn_provenance_and_variants(self):
        level, raw, overlay = self.import_synthetic()
        self.assertFalse(level["provenance"]["exact_original_runtime"])
        self.assertTrue(level["provenance"]["original_level_overlay_data"])
        self.assertEqual(level["provenance"]["source_rom"]["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(level["provenance"]["internal_file_ids"][TTC_PATH], 6)
        self.assertEqual(level["spawn"]["position"], [14.7, -29.55, 1.28])
        self.assertAlmostEqual(level["spawn"]["yaw"], math.radians(-140.0), places=3)
        ids = [v["id"] for v in level["variants"]]
        original_ids = [f"star_{n}_{c}" for n in range(1, 8) for c in ("slow", "fast", "stopped")]
        self.assertEqual(ids, original_ids + ["hundred_coins_" + v for v in original_ids])
        self.assertEqual(level["default_variant"], "star_1_slow")
        goals = {v["id"]: v.get("goal_star") for v in level["variants"] if v["id"].startswith("star_") and v["id"].endswith("_slow")}
        self.assertEqual(sorted(k for k, v in goals.items() if v), ["star_2_slow", "star_5_slow", "star_6_slow", "star_7_slow"])
        self.assertEqual(level["metadata"]["frame_rate"]["frames_per_second"], 30.0)

    def test_collectibles_switches_blocks_enemies_and_star_goals(self):
        level, _, _ = self.import_synthetic()
        by_id = {c["id"]: c for c in level["collectibles"]}
        coin = by_id["ds_ttc_coin_a0_t0_000"]
        self.assertEqual((coin["kind"], coin["position"], coin["variants"]), ("coin", [1.0, -2.0, 3.0], []))
        red = by_id["ds_ttc_red_coin_a0_t0_001"]
        self.assertEqual((red["kind"], red["value"]), ("red_coin", 2))
        self.assertEqual(red["variants"], [f"{prefix}star_6_{c}" for prefix in ("", "hundred_coins_") for c in ("slow", "fast", "stopped")])
        self.assertEqual(by_id["ds_ttc_coin_a0_t2_000"]["variants"], red["variants"])
        blue = by_id["ds_ttc_blue_coin_a0_t0_005"]
        self.assertEqual((blue["value"], blue["spawn"]["trigger"], blue["spawn"]["lifetime_steps"]), (5, "switch", 100))
        self.assertEqual(blue["spawn"]["source"], "ds_ttc_blue_coin_switch_a0_t0_004")
        star2 = by_id["ds_ttc_star_2_a0_t3_000"]
        self.assertEqual((star2["kind"], star2["spawn"]["source"]), ("star", "ds_ttc_star_switch_a0_t0_006"))
        self.assertEqual(star2["spawn"]["lifetime_steps"], 300)
        self.assertEqual(level["switches"][1]["source"]["nominal_lifetime_frames"], 300)
        self.assertEqual(star2["position"], [-18.1, 1.3, -8.7])
        self.assertEqual(by_id["ds_ttc_star_6_a0_t3_001"]["requires"], {"red_coins": 2})
        self.assertEqual(by_id["ds_ttc_star_7_a0_t1_000"]["requires"], {"stars": 2})
        silver = [c for c in level["collectibles"] if c["source"].get("silver_star")]
        self.assertEqual([c["id"] for c in silver], ["ds_ttc_silver_star_7_a0_t1_001", "ds_ttc_silver_star_7_a0_t1_002"])
        self.assertEqual(by_id["ds_ttc_star_5_a0_t3_002"]["variants"][0], "star_5_slow")
        self.assertEqual([s["id"] for s in level["switches"]], ["ds_ttc_blue_coin_switch_a0_t0_004", "ds_ttc_star_switch_a0_t0_006"])
        self.assertEqual(level["switches"][1]["variants"], [f"{prefix}star_2_{c}" for prefix in ("", "hundred_coins_") for c in ("slow", "fast", "stopped")])
        block = level["breakables"][0]
        self.assertEqual(block["id"], "ds_ttc_block_a0_t0_007")
        self.assertEqual(by_id["ds_ttc_block_coins_a0_t0_007"]["value"], 3)
        self.assertEqual(by_id["ds_ttc_block_coins_a0_t0_007"]["spawn"]["source"], block["id"])
        self.assertEqual([e["kind"] for e in level["enemies"]], ["goomba", "bobomb"])
        self.assertTrue(all(e["speed"] == 0 and "stationary" in e["source"]["notice"] for e in level["enemies"]))

    def test_hundred_coin_objectives_keep_the_original_entry_filters(self):
        level, _, _ = self.import_synthetic()
        goals = {v["id"]: v["goal_star"] for v in level["variants"] if v["id"].startswith("hundred_coins_")}
        self.assertEqual(len(goals), 21)
        self.assertEqual(set(goals.values()), {"ds_ttc_hundred_coin_star"})
        star = next(c for c in level["collectibles"] if c["id"] == "ds_ttc_hundred_coin_star")
        self.assertEqual(star["requires"], {"coins": 100})
        self.assertEqual(star["spawn"], {"trigger": "requirements", "at": "player", "offset": [0, 3, 0]})
        self.assertEqual((star["source"]["actor_id"], star["source"]["param"], star["source"]["event_bit"]), (0xb2, 0x20, 0x1f))
        for alias in goals:
            original = alias.removeprefix("hundred_coins_")
            for family in ("meshes", "collectibles", "switches", "breakables", "enemies", "poles", "hearts"):
                def active(variant):
                    return {e["id"] for e in level[family]
                            if e["id"] != star["id"] and (not e.get("variants") or variant in e["variants"])}
                self.assertEqual(active(alias), active(original), (alias, family))
        # The dynamic star is absent from the original seven mission goals.
        self.assertTrue(all(v.startswith("hundred_coins_") for v in star["variants"]))

    def test_thwomp_uses_verified_own_assets_nominal_cycle_and_original_yaw(self):
        level, _, _ = self.import_synthetic()
        actor = next(m for m in level["meshes"] if m.get("motion", {}).get("ds_thwomp"))
        self.assertEqual(actor["id"], "ds_ttc_thwomp_a0_t0_010")
        self.assertEqual(actor["position"], [5, 0, -3])
        self.assertEqual(actor["motion"]["ds_thwomp"],
                         {"unit_scale": .01, "ground_y": .5, "rise_y": 4, "texture_frames": 5})
        self.assertEqual(actor["source"]["collision_load_scale"], 0x199 / 4096)
        self.assertEqual(actor["source"]["source_contract"], thwomp.SOURCE)
        self.assertEqual(actor["variants"], [])  # source Thwomp ignores clock setting
        assets = level["metadata"]["original_level_data"]["thwomp_assets"]
        self.assertEqual(assets["owner_overlay"], 5)
        self.assertEqual([f["internal_file_id"] for f in assets["files"]], [0x2f4, 0x2f5, 0x2f6])

    def test_thwomp_import_rejects_missing_owner_and_assets(self):
        from import_sm64ds import build_thwomp_meshes, read_ttc_level_data, enrich_object_records
        raw, _ = ttc_synthetic_rom()
        files = nitrofs_files(raw)
        data = read_ttc_level_data(raw, files)
        parsed = enrich_object_records(data["parsed"], data["actor_table"])
        static = parse_ds_kcl(lz10_literals(kcl_fixture()))
        with self.assertRaisesRegex(FormatError, "asset missing"):
            build_thwomp_meshes(parsed, {k: v for k, v in files.items() if k != thwomp.KCL}, raw, data, 10, static)
        data["decoded_overlays"].pop(5)
        with self.assertRaisesRegex(FormatError, "owner"):
            build_thwomp_meshes(parsed, files, raw, data, 10, static)

    def test_mechanism_meshes_use_actor_kcl_tables_and_clock_variants(self):
        level, _, _ = self.import_synthetic(floor_classes=True)
        meshes = {m["id"]: m for m in level["meshes"][1:] if "_mech_" in m["id"]}
        self.assertEqual(sorted(meshes), [f"ds_ttc_mech_ct_mecha01_a0_t0_002_{c}" for c in ("fast", "slow", "stopped")])
        slow = meshes["ds_ttc_mech_ct_mecha01_a0_t0_002_slow"]
        self.assertEqual(slow["position"], [5.0, 6.0, -7.0])
        self.assertAlmostEqual(slow["rotation"][1], math.pi / 4, places=6)
        self.assertAlmostEqual(slow["motion"]["speed"], 16384 * math.tau / 65536 * 30 / 158)
        self.assertEqual(slow["motion_reference"]["fidelity"], "reference_approximation")
        self.assertEqual(slow["motion_reference"]["rom_values"], {"step_units": 16384, "wait_frames": 120})
        self.assertNotIn("motion", meshes["ds_ttc_mech_ct_mecha01_a0_t0_002_stopped"])
        self.assertEqual(slow["surfaces"], ["SM64DS_CT_MECHA01_CLPS_2"])
        self.assertTrue(level["player_physics"]["ds_motion"])
        self.assertEqual(level["ds_floor_classes"], {"SM64DS_CLPS_2_DEATH_PLANE": 0,
                                                   "SM64DS_CT_MECHA01_CLPS_2": 3, "SM64DS_DOSUN_CLPS_0": 1})
        blocks = level["metadata"]["original_level_data"]["clps_blocks_in_overlay"]
        self.assertEqual(next(b["overlay_offset"] for b in blocks if b["actor"] == "CT_MECHA01"), MECH_CLPS_AT)
        self.assertEqual(slow["variants"], [f"{prefix}star_{n}_slow" for prefix in ("", "hundred_coins_") for n in range(1, 8)])
        self.assertEqual(slow["source"]["internal_name"], "CT_MECHA01")
        assets = level["metadata"]["original_level_data"]["mechanism_assets"]["CT_MECHA01"]
        self.assertEqual(assets["kcl"]["path"], MECH_KCL)
        self.assertEqual(assets["kcl"]["internal_file_id"], 9)

    def test_unmapped_records_are_reported_with_hashes(self):
        level, _, overlay = self.import_synthetic()
        report = level["metadata"]["import_report"]
        names = {r["internal_name"] for r in report["unsupported_records"] if r.get("internal_name")}
        self.assertEqual(names, set())  # every synthetic object has a framework entity, mechanism or spawn
        mapped = {(r["area"], r["category"], r["star_filter"], r["index"]): r for r in report["mapped_records"]}
        mech = mapped[(0, "standard", 0, 2)]
        self.assertEqual((mech["internal_name"], mech["actor_id"]), ("CT_MECHA01", 108))
        self.assertEqual(mech["sha256"], hashlib.sha256(overlay[0x220:0x230]).hexdigest())
        counts = report["counts"]
        self.assertEqual((counts["records_total"], counts["mechanism_meshes"], counts["enemies"], counts["thwomp_meshes"]), (19, 3, 2, 1))
        self.assertEqual(level["metadata"]["original_level_data"]["object_actor_table"]["verified_against_reference"], True)
        records = [r for t in level["metadata"]["original_level_data"]["object_tables"] for s in t["sub_tables"] for r in s["records"]]
        self.assertEqual(len(records), 19)
        for record in records:
            self.assertEqual(record["sha256"], hashlib.sha256(bytes.fromhex(record["raw_hex"])).hexdigest())

    def test_uncompressed_overlay_gives_identical_data(self):
        packed, _, _ = self.import_synthetic(compress_level=True)
        plain, _, _ = self.import_synthetic(compress_level=False)
        for level in (packed, plain):
            for key in ("source_rom", "source_overlays", "source_files"):
                level["provenance"].pop(key, None)
        self.assertEqual(packed, plain)

    def test_missing_ambiguous_or_inconsistent_descriptors_are_refused(self):
        cases = (({"extra_descriptor": True}, "exactly one"), ({"clps_magic": b"NOPE"}, "exactly one"),
                 ({"clps_count": 2}, "CLPS"), ({"mechanism_35": mechanism_overlay_35(anchors=False)}, "located 0 times"))
        for options, text in cases:
            with self.subTest(options), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "ttc.nds"
                path.write_bytes(ttc_synthetic_rom(**options)[0])
                with self.assertRaisesRegex(FormatError, text):
                    import_original_rom(path)

    def test_cli_original_mode_never_overwrites_and_keeps_rom(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rom_path, output = directory / "ttc.nds", directory / "original.json"
            raw = ttc_synthetic_rom()[0]
            rom_path.write_bytes(raw)
            cmd = [sys.executable, str(ROOT / "tools/import_sm64ds.py"), "--rom", str(rom_path), "--output", str(output),
                   "--mode", "original"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("exact_original_runtime=false", result.stdout)
            written = json.loads(output.read_text(encoding="utf8"))
            self.assertFalse(written["provenance"]["exact_original_runtime"])
            self.assertEqual(subprocess.run(cmd, capture_output=True, text=True).returncode, 2)
            self.assertEqual(subprocess.run(cmd + ["--spawn", "0", "0", "0", "--force"], capture_output=True, text=True).returncode, 2)
            self.assertEqual(rom_path.read_bytes(), raw)


LOCAL_ROM = Path(os.environ.get("MARIO_RL_ROM_DIR", ROOT / "roms")) / "Super Mario 64 DS (USA) (Rev 1).nds"


class OptionalLocalOriginalDataIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LOCAL_ROM.is_file():
            raise unittest.SkipTest("user's local NDS ROM is optional")
        cls.before = hashlib.sha256(LOCAL_ROM.read_bytes()).hexdigest()
        cls.level, _, cls.files = import_original_rom(LOCAL_ROM)

    def tables(self):
        data = self.level["metadata"]["original_level_data"]
        return data, {(t["area"], s["index"]): s for t in data["object_tables"] for s in t["sub_tables"]}

    def test_optional_amps_are_mapped_in_the_import_report_and_enable_ds_motion(self):
        level, _, _ = import_original_rom(LOCAL_ROM, amps=True, random_clock=True)
        amps = [enemy for enemy in level["enemies"] if enemy["kind"] == "ds_amp"]
        self.assertEqual(len(amps), 2)
        self.assertTrue(level["player_physics"]["ds_motion"])
        self.assertIn("star_1_random", [variant["id"] for variant in level["variants"]])
        for amp in amps:
            self.assertEqual(amp["variants"], [])  # Both records apply to every clock and star.
            self.assertEqual(amp["ds_amp"]["unit_scale"], 0.01)
        metadata = level["metadata"]
        report = metadata["import_report"]
        mapped = [record for record in report["mapped_records"] if record.get("internal_name") == "BIRIKYU"]
        self.assertEqual(len(mapped), 2)
        self.assertFalse(any(record.get("internal_name") == "BIRIKYU" for record in report["unsupported_records"]))
        self.assertFalse(any("Amp, Flame Chomp" in note for note in metadata["limitations"]))

    def test_optional_sign_import_matches_the_recorded_idle_pose(self):
        level, _, _ = import_original_rom(LOCAL_ROM, signs=True)
        measurement = json.loads((ROOT / "benchmarks/ds_ttc_sign_20261204.json").read_text(encoding="utf-8"))
        source = measurement["game"]["sign"]
        signs = [mesh for mesh in level["meshes"] if mesh.get("source", {}).get("internal_name") == "TATEFUDA"]
        self.assertEqual(len(signs), 1)
        sign = signs[0]
        self.assertEqual(sign["position"], [value / 4096 / 100 for value in source["position_fixed"]])
        self.assertAlmostEqual(sign["rotation"][1], source["yaw"] * math.tau / 65536)
        self.assertEqual(sign["source"]["param"], source["parameter"])
        self.assertEqual(sign["source"]["collision_load_scale"], 0x199 / 0x1000)
        self.assertEqual(len(sign["triangles"]), 10)
        self.assertEqual(sign["variants"], [])
        self.assertEqual(level["player_physics"], self.level["player_physics"])

        report = level["metadata"]["import_report"]
        self.assertTrue(any(record.get("entity") == sign["id"] for record in report["mapped_records"]))
        self.assertFalse(any(record.get("internal_name") == "TATEFUDA" for record in report["unsupported_records"]))
        self.assertFalse(any(mesh.get("id") == sign["id"] for mesh in self.level["meshes"]))

    def test_floor_classes_cover_all_enabled_collision_surfaces(self):
        level, _, _ = import_original_rom(LOCAL_ROM, signs=True, floor_classes=True, random_clock=True)
        floor_classes = level["ds_floor_classes"]
        self.assertEqual(set(floor_classes), {surface for mesh in level["meshes"] for surface in mesh["surfaces"]})
        self.assertEqual(floor_classes["SM64DS_DOSUN_CLPS_0"], 1)
        self.assertEqual(floor_classes["SM64DS_DOSUN_CLPS_1"], 0)
        self.assertEqual(floor_classes["SM64DS_TATEFUDA_CLPS_0"], 0)

    def test_optional_heave_ho_throw_uses_the_placement_and_enables_ds_motion(self):
        level, _, _ = import_original_rom(LOCAL_ROM, heave_ho_throw=True)
        throws = [enemy for enemy in level["enemies"] if enemy["kind"] == "ds_thrower"]
        self.assertEqual(len(throws), 1)
        self.assertEqual(throws[0]["position"], [6.0, -0.2, 10.0])
        self.assertEqual(throws[0]["ds_throw"], {"yaw": 0, "unit_scale": 0.01})
        self.assertTrue(level["player_physics"]["ds_motion"])
        self.assertFalse(any(enemy["kind"] == "ds_thrower" for enemy in self.level["enemies"]))

    def test_optional_heave_ho_motion_uses_the_same_placement(self):
        level, _, _ = import_original_rom(LOCAL_ROM, heave_ho_motion=True)
        throws = [enemy for enemy in level["enemies"] if enemy["kind"] == "ds_thrower"]
        self.assertEqual(len(throws), 1)
        self.assertEqual(throws[0]["position"], [6.0, -0.2, 10.0])
        self.assertEqual(throws[0]["ds_throw"], {"yaw": 0, "unit_scale": 0.01, "mobile": True})
        self.assertTrue(level["player_physics"]["ds_motion"])

    def test_optional_flame_chomp_uses_the_original_placement(self):
        level, _, _ = import_original_rom(LOCAL_ROM, flame_chomp=True)
        flames = [enemy for enemy in level["enemies"] if enemy["kind"] == "ds_flame"]
        self.assertEqual(len(flames), 1)
        self.assertEqual(flames[0]["position"], [4.0, -23.3, -2.0])
        self.assertEqual(flames[0]["ds_flame"], {"yaw": 0, "unit_scale": 0.01})
        self.assertFalse(any(enemy["kind"] == "ds_flame" for enemy in self.level["enemies"]))

    def test_optional_enemy_tag_links_the_original_spawner(self):
        level, _, _ = import_original_rom(LOCAL_ROM, enemy_spawners=True)
        spawner, = level["ds_enemy_spawners"]
        self.assertEqual(spawner["position"], [-7.2, -40.1, 5.87])
        self.assertEqual(spawner["tag_position"], [-7.2, -47.1, 5.87])
        self.assertEqual((spawner["tag_radius"], spawner["tag_height"], spawner["hold_controls"]), (3, 4, 150))
        records = level["metadata"]["import_report"]["mapped_records"]
        self.assertEqual({r["internal_name"] for r in records if r.get("entity") == spawner["id"]},
                         {"ENEMY_SWITCH", "ENEMY_CREATE"})
        self.assertNotIn("ds_enemy_spawners", self.level)

    def test_descriptor_and_internal_ids_come_from_the_rom(self):
        data, _ = self.tables()
        descriptor = data["descriptor"]
        self.assertEqual([descriptor[k] for k in ("model_file_id", "collision_file_id", "minimap_tiles_file_id",
                                                   "minimap_palette_file_id")], [1574, 1572, 1575, 1576])
        self.assertEqual(self.level["provenance"]["internal_file_ids"][TTC_PATH], 1572)
        overlay = self.level["provenance"]["source_overlays"][0]
        self.assertEqual((overlay["overlay_id"], overlay["ram_address"], descriptor["overlay_offset"]), (35, 0x21082C0, 0xF1C))
        self.assertEqual(descriptor["raw_hex"], "8c941002" "6c911002" "26062406" "27062806" "90911002" "01005802")

    def test_entrances_objects_and_star_filtered_tables_have_the_decoded_counts(self):
        data, subs = self.tables()
        entrances = subs[(-1, 2)]
        self.assertEqual((entrances["category_name"], entrances["count"]), ("entrance", 4))
        self.assertEqual(entrances["records"][0]["position"], [1470, -3010, 128])
        self.assertEqual([(s["category_name"], s["star_filter"], s["count"]) for k, s in sorted(subs.items()) if k[0] == 0],
                         [("standard", 0, 90), ("simple", 0, 31), ("standard", 6, 1), ("simple", 7, 6)])
        self.assertEqual(data["clps"]["count"], 12)
        self.assertEqual(data["object_record_count"], 142)
        self.assertTrue(data["object_actor_table"]["verified_against_reference"])
        names = [r["reference"]["internal_name"] for k, s in subs.items() for r in s["records"] if r.get("reference")]
        self.assertEqual(names.count("RED_COIN"), 8)
        self.assertEqual(names.count("SILVER_STAR"), 5)
        for sub in subs.values():
            for record in sub["records"]:
                if record.get("reference"):
                    self.assertTrue(record["reference"]["rom_actor_matches"], record)

    def test_mechanism_tables_and_meshes_come_from_rom_overlays(self):
        data, _ = self.tables()
        tables = data["mechanism_tables"]["tables"]
        self.assertEqual(tables["gear_speed"]["values"], [200, 400])
        self.assertEqual(tables["cog_step"]["values"], [-1092, -3276])
        self.assertEqual(tables["platform_spin_step"]["values"], [200, 600, 200, 0])
        self.assertEqual(tables["pendulum_accel"]["values"], [13, 22, 13, 0])
        self.assertEqual(tables["belt_speed"]["values"], [4096, 8192, 0, 0])
        self.assertEqual(tables["elevator_speed"]["values"], [24576, 40960, 24576, 0])
        self.assertEqual(tables["block_step"]["values"], [16384, 21845])
        self.assertEqual({v["overlay_id"] for v in data["mechanism_tables"]["bases"].values()}, {35, 65})
        meshes = self.level["meshes"][1:]
        self.assertEqual(len(meshes), 164)
        self.assertEqual(len({m["id"] for m in meshes}), 164)
        fidelity = collections.Counter((m["source"]["internal_name"], m["motion_reference"]["fidelity"])
                                       for m in meshes if "motion_reference" in m)
        for name in ("CT_MECHA06", "CT_MECHA11", "CT_MECHA09", "CT_MECHA04L", "CT_MECHA04S"):
            self.assertEqual(fidelity[(name, "reference_approximation")], 0, name)
        self.assertEqual(sum(v for (n, f), v in fidelity.items() if f == "reference_approximation"), 50)
        gears = [m for m in meshes if m["source"]["internal_name"] == "CT_MECHA06" and m["id"].endswith("_fast")]
        self.assertEqual(len(gears), 5)
        self.assertTrue(all(abs(m["motion"]["speed"] - 400 * math.tau / 65536 * 30) < 1e-9 for m in gears))
        decorative = data["mechanism_assets"]
        self.assertEqual(decorative["CT_MECHA12L"]["role"], "visual only (model, no collision)")
        names = {r["internal_name"] for r in self.level["metadata"]["import_report"]["unsupported_records"] if r.get("internal_name")}
        self.assertTrue({"CT_MECHA12L", "CT_MECHA12S", "BIRIKYU", "KERONPA", "POPOI"} <= names)

    def test_blocks_are_solid_until_they_break(self):
        solid = {m["id"]: m for m in self.level["meshes"] if m["id"].endswith("_solid")}
        for block in self.level["breakables"]:
            mesh = solid.pop(block["id"] + "_solid")
            self.assertEqual((mesh["position"], mesh["block_signal"]), (block["position"], block["break_signal"]))
            # A body that stands on the solid block touches it, so that a ground pound there breaks it.
            for axis in range(3):
                self.assertAlmostEqual(block["size"][axis], 2 * max(v[axis] for v in mesh["vertices"]) + 0.04, places=6)
        self.assertFalse(solid)
        # Mario lands on Wario's brick 3 m above its placement, and it stands turned by an eighth of a turn.
        brick = next(m for m in self.level["meshes"] if "wario_brick" in m["id"])
        self.assertAlmostEqual(brick["position"][1] + max(v[1] for v in brick["vertices"]), 23.64)
        self.assertAlmostEqual(brick["rotation"][1], math.pi / 4, places=6)

    def test_playable_content_variants_and_goals(self):
        level = self.level
        self.assertFalse(level["provenance"]["exact_original_runtime"])
        kinds = collections.Counter(c["kind"] for c in level["collectibles"])
        self.assertEqual(kinds, {"coin": 25, "red_coin": 8, "star": 13, "one_up": 1, "power_flower": 2, "cap_wario": 2})
        self.assertEqual((len(level["switches"]), len(level["breakables"]), len(level["enemies"]), len(level["variants"])), (2, 13, 6, 42))
        goals = {v["id"]: v["goal_star"] for v in level["variants"] if v["id"].startswith("star_") and v["id"].endswith("_slow")}
        self.assertEqual(len(goals), 7)
        stars = {c["id"]: c for c in level["collectibles"] if c["kind"] == "star"}
        self.assertEqual(stars[goals["star_6_slow"]]["requires"], {"red_coins": 8})
        self.assertEqual(stars[goals["star_7_slow"]]["requires"], {"stars": 5})
        self.assertEqual(stars[goals["star_2_slow"]]["spawn"]["trigger"], "switch")
        self.assertEqual(sum(1 for c in stars.values() if c["source"].get("silver_star")), 5)
        self.assertTrue(all(c["variants"] == [f"{prefix}star_6_{k}" for prefix in ("", "hundred_coins_") for k in ("slow", "fast", "stopped")]
                            for c in level["collectibles"] if c["kind"] == "red_coin"))
        self.assertEqual(level["spawn"]["position"], [14.7, -29.55, 1.28])
        self.assertEqual(len(level["meshes"][0]["triangles"]), 1102)
        self.assertLess(max(level["meshes"][0]["metadata"]["clps_indices"]), level["meshes"][0]["metadata"]["clps_count"])
        self.assertEqual(len(self.level["metadata"]["original_level_data"]["clps_blocks_in_overlay"]), 13)

    def test_committed_output_matches_regeneration_when_present(self):
        committed = ROOT / "levels/ttc_ds_original.json"
        if not committed.is_file():
            self.skipTest("levels/ttc_ds_original.json has not been generated")
        stored = json.loads(committed.read_text(encoding="utf8"))
        stored["provenance"]["source_rom"].pop("path")
        # The committed level carries the random clock; the class fixture does not.
        fresh = json.loads(json.dumps(import_original_rom(
            LOCAL_ROM, random_clock=True, source_actors="approximated")[0]))
        fresh["provenance"]["source_rom"].pop("path")
        # The retained import snapshot predates the nominal Silver Star
        # runtime. Permit only the five identified notice migrations; every
        # geometry, placement, parameter and other report field remains exact.
        from sm64ds_silver_star import NOTICE
        historical = "Silver Star adapted as a non-goal star; the bounce (kind 1) is not modeled."
        silver_records = [r for r in stored["metadata"]["import_report"]["mapped_records"]
                          if r.get("internal_name") == "SILVER_STAR"]
        self.assertEqual(len(silver_records), 5)
        for record in silver_records:
            self.assertIn(record["reason"], (historical, NOTICE))
            record["reason"] = NOTICE
        for committed_mesh, fresh_mesh in zip(stored["meshes"], fresh["meshes"]):
            committed_motion = committed_mesh.get("motion", {})
            fresh_motion = fresh_mesh.get("motion", {})
            if "axis" in committed_motion and "axis" in fresh_motion:
                # The runtime reads motion axes into f32 components. A libm
                # rounding difference smaller than that precision is invisible.
                self.assertEqual(
                    struct.pack("<3f", *committed_motion["axis"]),
                    struct.pack("<3f", *fresh_motion["axis"]),
                    committed_mesh["id"],
                )
                committed_motion["axis"] = fresh_motion["axis"]
        self.assertEqual(stored, fresh)

    def test_rom_was_not_modified(self):
        self.assertEqual(self.before, hashlib.sha256(LOCAL_ROM.read_bytes()).hexdigest())


class OptionalLocalDsIntegration(unittest.TestCase):
    @unittest.skipUnless(LOCAL_ROM.is_file(), "user's local NDS ROM is optional")
    def test_real_ds_ttc_contains_genuine_fixed_point_collision(self):
        before = hashlib.sha256(LOCAL_ROM.read_bytes()).hexdigest()
        level, _, files = import_rom(LOCAL_ROM)
        self.assertEqual(len(files), 1833)
        self.assertEqual(files[TTC_PATH].file_id, 1330)
        self.assertEqual(len(level["meshes"][0]["triangles"]), 1102)
        self.assertEqual(level["meshes"][0]["metadata"]["position_count"], 323)
        self.assertEqual(before, hashlib.sha256(LOCAL_ROM.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
