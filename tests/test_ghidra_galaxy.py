import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import ghidra_galaxy  # noqa: E402


class GhidraGalaxyTest(unittest.TestCase):
    def test_reads_functions_from_a_symbol_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "symbols.txt"
            path.write_text(
                "updateWalkSpeed__5MarioFv = .text:0x803AE800; // type:function size:0x4C8\n"
                "lbl_806C3600 = .rodata:0x806C3600; // type:object size:0x5\n"
                "fn_803AECD0 = .text:0x803AECD0; // type:function size:0x100 scope:global\n",
                encoding="utf8")
            table = ghidra_galaxy.symbols(path)
        self.assertEqual(table, {"updateWalkSpeed__5MarioFv": (0x803AE800, 0x4C8),
                                 "fn_803AECD0": (0x803AECD0, 0x100)})

    def test_paired_singles_become_nops_inside_named_functions_only(self):
        base = ghidra_galaxy.BASE
        words = [0x9421FFB0,  # stwu r1: kept
                 0xF3E10048,  # psq_st (opcode 60): replaced
                 0x10000000,  # opcode 4 (ps_*): replaced
                 0xE3E10048,  # psq_l (opcode 56) outside the function: kept
                 ]
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "mem.bin"
            image.write_bytes(b"".join(struct.pack(">I", w) for w in words))
            table = {"f": (base, 12)}
            copy = ghidra_galaxy.patched(image, table, Path(tmp))
            out = struct.unpack(">4I", copy.read_bytes())
            lost = ghidra_galaxy.replaced(image.read_bytes(), base, 12)
        self.assertEqual(out, (0x9421FFB0, 0x60000000, 0x60000000, 0xE3E10048))
        self.assertEqual(lost, [hex(base + 4), hex(base + 8)])


if __name__ == "__main__":
    unittest.main()
