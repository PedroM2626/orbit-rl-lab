"""The change of character in the temporary Dolphin, on a made-up memory. No game is needed."""
import struct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_galaxy_constants import JUMPS  # noqa: E402
import dolphin_character as character  # noqa: E402

BASE, HOST = 0x80000000, 0x7F0000000000
ACTOR, CONST, TABLES = 0x1000, 0x4000, (0x5000, 0x6000, 0x7000)


class Memory:
    """24 MB at BASE; the reader of the bridge knows them at HOST in the emulator."""

    def __init__(self, tables, number=0):
        self.data = bytearray(character.MAIN_BYTES)
        self.mem1 = HOST
        for table, who in zip(TABLES, ("mario", "luigi", "mario")):
            struct.pack_into(">9f", self.data, table, *JUMPS[who])
        words = [BASE + t for t in TABLES[:tables]] + [number]
        struct.pack_into(f">{len(words)}I", self.data, CONST, *words)
        struct.pack_into(">I", self.data, ACTOR + 0x23C, BASE + CONST)
        struct.pack_into(">I", self.data, ACTOR + 0x40, BASE + 0x9000)  # points at something else

    def read_bytes(self, address, size):
        assert BASE <= address and address + size <= BASE + len(self.data)
        return bytes(self.data[address - BASE:address - BASE + size])


class CharacterTest(unittest.TestCase):
    def play(self, memory, keeps=True):
        writes = []

        def write(process, host, value):
            writes.append((process, host, value))
            if keeps:
                struct.pack_into(">I", memory.data, host - HOST, value)

        emulator = SimpleNamespace(memory=SimpleNamespace(reader=memory), process="ours")
        return character.Character(emulator, write), writes

    def test_only_the_number_of_the_table_changes(self):
        for tables in (2, 3):  # Galaxy 1 and Galaxy 2
            memory = Memory(tables)
            before = bytes(memory.data)
            player, writes = self.play(memory)
            number = player.use("luigi", BASE + ACTOR)
            at = CONST + 4 * tables
            self.assertEqual(number, BASE + at)
            self.assertEqual(writes, [("ours", HOST + at, 1)])
            self.assertEqual(player.current(number), "luigi")
            changed = [i for i, (a, b) in enumerate(zip(before, memory.data)) if a != b]
            self.assertEqual(changed, [at + 3])

    def test_a_memory_without_the_two_tables_is_left_alone(self):
        memory = Memory(2)
        struct.pack_into(">f", memory.data, TABLES[1] + 8, 36.0)
        player, writes = self.play(memory)
        with self.assertRaises(RuntimeError):
            player.use("luigi", BASE + ACTOR)
        self.assertEqual(writes, [])

    def test_a_change_that_does_not_hold_is_reported(self):
        player, _ = self.play(Memory(2), keeps=False)
        with self.assertRaises(RuntimeError):
            player.use("luigi", BASE + ACTOR)

    def test_a_closed_emulator_is_not_written_to(self):
        with self.assertRaises(RuntimeError):
            character.write_word(SimpleNamespace(poll=lambda: 0, pid=0), HOST, 1)


if __name__ == "__main__":
    unittest.main()
