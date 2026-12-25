"""Authored binary fixtures; optional local-asset checks never require game data."""
import math
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from galaxy_formats import FormatError, bcsv_hash, decompress, parse_bck_turn, parse_bcsv, parse_kcl, rarc_files


def yaz0_literals(raw):
    stream = bytearray(b"Yaz0" + struct.pack(">I", len(raw)) + bytes(8))
    for start in range(0, len(raw), 8):
        stream.append(255)
        stream.extend(raw[start:start + 8])
    return bytes(stream)


def rarc_fixture():
    raw = bytearray(0x100)
    raw[:4] = b"RARC"
    struct.pack_into(">III", raw, 4, len(raw), 0x20, 0xC0)
    struct.pack_into(">6I", raw, 0x20, 2, 0x20, 3, 0x40, 30, 0x80)
    struct.pack_into(">4sIHHI", raw, 0x40, b"ROOT", 0, 0, 2, 0)
    struct.pack_into(">4sIHHI", raw, 0x50, b"SUB ", 5, 0, 1, 2)
    struct.pack_into(">HHHHIII", raw, 0x60, 0xFFFF, 0, 0x0200, 5, 1, 16, 0)
    struct.pack_into(">HHHHIII", raw, 0x74, 0, 0, 0x1100, 9, 0, 4, 0)
    struct.pack_into(">HHHHIII", raw, 0x88, 1, 0, 0x1100, 19, 4, 3, 0)
    raw[0xA0:0xA0 + 30] = b"root\0sub\0hello.txt\0values.bin\0"
    raw[0xE0:0xE7] = b"ROOTSUB"
    return bytes(raw)


def bcsv_fixture():
    fields = [(bcsv_hash("name"), 0xFFFFFFFF, 0, 0, 6),
              (bcsv_hash("pos_x"), 0xFFFFFFFF, 4, 0, 2),
              (bcsv_hash("Obj_arg0"), 0xFFFFFFFF, 8, 0, 0),
              (0xDEADBEEF, 0xF0, 12, 4, 4),
              (bcsv_hash("custom_byte"), 0xFF, 14, 0, 5),
              (bcsv_hash("inline"), 0xFFFFFFFF, 16, 0, 1),
              (bcsv_hash("TestZone"), 0xFFFFFFFF, 48, 0, 3)]
    offset, stride = 16 + len(fields) * 12, 52
    raw = bytearray(struct.pack(">4I", 1, len(fields), offset, stride))
    for field in fields:
        raw.extend(struct.pack(">IIHBB", *field))
    row = bytearray(stride)
    struct.pack_into(">IfIHB", row, 0, 0, 1.25, 0xFFFFFFFF, 0xFFF0, 0xFF)
    row[16:16 + 4] = "星空".encode("shift_jis")
    struct.pack_into(">I", row, 48, 0x80000001)
    raw.extend(row)
    raw.extend(b"AuthoredObject\0")
    return bytes(raw)


def kcl_fixture():
    # One upward-facing right triangle: A=(0,0,0), B=(0,0,3), C=(2,0,0).
    raw = bytearray(60)
    struct.pack_into(">4I", raw, 0, 60, 72, 104, 136)
    struct.pack_into(">f", raw, 16, 40)
    raw.extend(struct.pack(">3f", 0, 0, 0))
    for normal in [(0, 1, 0), (0, 0, 1), (1, 0, 0), (3 / math.sqrt(13), 0, 2 / math.sqrt(13))]:
        raw.extend(struct.pack(">3f", *normal))
    raw.extend(struct.pack(">f6H", 6 / math.sqrt(13), 0, 0, 1, 2, 3, 7))
    raw.extend(bytes(4))
    return bytes(raw)


class Yaz0Tests(unittest.TestCase):
    def test_raw_passthrough_and_literal_groups(self):
        self.assertEqual(decompress(b"plain"), b"plain")
        for raw in [b"", b"A", bytes(range(255))]:
            self.assertEqual(decompress(yaz0_literals(raw)), raw)

    def test_short_and_extended_overlapping_references(self):
        short = b"Yaz0" + struct.pack(">I", 8) + bytes(8) + b"\xC0AB\x40\x01"
        long = b"Yaz0" + struct.pack(">I", 30) + bytes(8) + b"\x80Z\x00\x00\x0B"
        self.assertEqual(decompress(short), b"ABABABAB")
        self.assertEqual(decompress(long), b"Z" * 30)

    def test_truncation_invalid_distance_size_and_quota(self):
        header = b"Yaz0" + struct.pack(">I", 3) + bytes(8)
        for data in [b"Yaz0", header, header + b"\0\x10\0", header + b"\x80A\x10\0"]:
            with self.subTest(data=data), self.assertRaises(FormatError):
                decompress(data)
        with self.assertRaises(FormatError):
            decompress(yaz0_literals(b"123"), max_output_size=2)


class RarcTests(unittest.TestCase):
    def test_raw_and_compressed_archive_relative_paths(self):
        expected = {"hello.txt": b"ROOT", "sub/values.bin": b"SUB"}
        self.assertEqual(rarc_files(rarc_fixture()), expected)
        self.assertEqual(rarc_files(yaz0_literals(rarc_fixture())), expected)

    def test_corrupt_offsets_cycles_and_unsafe_names(self):
        cycle = bytearray(rarc_fixture())
        struct.pack_into(">I", cycle, 0x68, 0)
        offset = bytearray(rarc_fixture())
        struct.pack_into(">I", offset, 0x7C, 0x10000)
        name = rarc_fixture().replace(b"sub\0", b"a/b\0")
        for raw in [rarc_fixture()[:-1], bytes(cycle), bytes(offset), name]:
            with self.subTest(size=len(raw)), self.assertRaises(FormatError):
                rarc_files(raw)


class BcsvTests(unittest.TestCase):
    def test_all_types_hashes_masks_signed_values_and_strings(self):
        rows = parse_bcsv(bcsv_fixture(), ["inline", "custom_byte", "TestZone"])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["name"], "AuthoredObject")
        self.assertEqual(row["Obj_arg0"], -1)
        self.assertEqual(row["pos_x"], 1.25)
        self.assertEqual(row["[DEADBEEF]"], 15)
        self.assertEqual(row["custom_byte"], -1)
        self.assertEqual(row["inline"], "星空")
        self.assertEqual(row["TestZone"], -2147483647)
        self.assertEqual(parse_bcsv(b""), [])

    def test_dictionary_names_and_malformed_tables(self):
        self.assertIn("renamed", parse_bcsv(bcsv_fixture(), {0xDEADBEEF: "renamed"})[0])
        bad_offset = bytearray(bcsv_fixture())
        struct.pack_into(">I", bad_offset, 8, 0)
        bad_kind = bytearray(bcsv_fixture())
        bad_kind[27] = 9
        for raw in [bcsv_fixture()[:12], bytes(bad_offset), bytes(bad_kind), bcsv_fixture()[:-1]]:
            with self.subTest(size=len(raw)), self.assertRaises(FormatError):
                parse_bcsv(raw)


class KclTests(unittest.TestCase):
    def test_prism_reconstruction_scale_winding_and_pa_index(self):
        mesh = parse_kcl(kcl_fixture(), scale=.01)
        self.assertEqual(mesh["triangles"], [[0, 1, 2]])
        expected = [[0, 0, 0], [0, 0, .03], [.02, 0, 0]]
        for point, target in zip(mesh["vertices"], expected):
            for coordinate, value in zip(point, target):
                self.assertAlmostEqual(coordinate, value, places=7)
        self.assertEqual(mesh["groups"], [7])
        self.assertEqual(mesh["surfaces"], ["KCL_GROUP_7"])
        self.assertAlmostEqual(mesh["metadata"]["thickness"], .4)

    def test_invalid_prisms_and_offsets_fail(self):
        invalid_index = bytearray(kcl_fixture())
        struct.pack_into(">H", invalid_index, 124, 999)
        invalid_plane = bytearray(kcl_fixture())
        struct.pack_into(">H", invalid_plane, 130, 0)
        invalid_offset = bytearray(kcl_fixture())
        struct.pack_into(">I", invalid_offset, 0, 0)
        for raw in [kcl_fixture()[:30], bytes(invalid_index), bytes(invalid_plane), bytes(invalid_offset)]:
            with self.subTest(size=len(raw)), self.assertRaises(FormatError):
                parse_kcl(raw)


def bck_fixture(axis=2, kind=1):
    """One joint: a straight quarter turn over ten frames in one track, and the other tracks at rest."""
    tracks = bytearray()
    for each in range(3):
        for what in range(3):
            tracks += struct.pack(">3H", *((2, 1, 0) if (each, what) == (axis, kind) else (1, 0, 0)))
    turns = struct.pack(">7h", 0, 0, 0, -1638, 10, -16384, -1638)
    at = 36
    offsets = (at, at + 56, at + 60, at + 76)
    body = b"ANK1" + struct.pack(">I2b5H4I", 0, 0, 0, 10, 1, 1, 7, 1, *offsets)
    body += tracks + bytes(2) + struct.pack(">f", 1) + turns + bytes(2) + struct.pack(">f", 0)
    return b"J3D1bck1" + bytes(24) + body


class BckTests(unittest.TestCase):
    def test_one_turn_is_read_at_every_frame(self):
        axis, angles = parse_bck_turn(bck_fixture())
        self.assertEqual((axis, len(angles)), (2, 11))
        self.assertAlmostEqual(angles[0], 0)
        self.assertAlmostEqual(angles[5], -45, places=1)
        self.assertAlmostEqual(angles[10], -90)
        self.assertEqual(parse_bck_turn(bck_fixture(axis=0))[0], 0)

    def test_other_animations_are_refused(self):
        for raw in [bck_fixture(kind=2), bck_fixture()[:70], b"J3D1bck1", bytes(200)]:
            with self.subTest(size=len(raw)), self.assertRaises(FormatError):
                parse_bck_turn(raw)


LOCAL_OBJECT = ROOT / "local_assets/smg1/ObjectData/DATA/files/ObjectData/HoleBeltConveyerPartsA.arc"
LOCAL_STAGE = ROOT / "local_assets/smg2/StageData/DATA/files/StageData/SecretAthleticGalaxy/SecretAthleticGalaxyMap.arc"


class OptionalLocalAssetTests(unittest.TestCase):
    @unittest.skipUnless(LOCAL_OBJECT.is_file(), "user-supplied Galaxy assets are optional")
    def test_real_sweet_sweet_collision_and_pa_groups(self):
        files = rarc_files(LOCAL_OBJECT.read_bytes())
        mesh = parse_kcl(next(data for name, data in files.items() if name.lower().endswith(".kcl")))
        attributes = parse_bcsv(next(data for name, data in files.items() if name.lower().endswith(".pa")))
        self.assertEqual(len(mesh["triangles"]), 216)
        self.assertTrue(all(0 <= group < len(attributes) for group in mesh["groups"]))
        self.assertTrue(all("Floor_code" in row for row in attributes))
        self.assertLess(min(point[0] for point in mesh["vertices"]), -799)
        self.assertGreater(max(point[0] for point in mesh["vertices"]), 799)

    @unittest.skipUnless(LOCAL_STAGE.is_file(), "user-supplied Galaxy assets are optional")
    def test_real_twisty_stage_placements_and_spawn(self):
        files = rarc_files(LOCAL_STAGE.read_bytes())
        start = next(data for name, data in files.items() if name.lower().endswith("startinfo"))
        rows = parse_bcsv(start)
        self.assertEqual(rows[0]["name"], "Mario")
        self.assertEqual(rows[0]["MarioNo"], 0)
        self.assertEqual(rows[0]["pos_y"], -1200)


if __name__ == "__main__":
    unittest.main()
