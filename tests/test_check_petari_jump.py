import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_petari_jump as jump  # noqa: E402

DOWN = np.array([0.0, -1.0, 0.0])


def raw(game, down, timer, kind, hold=False, spin=0):
    flag_at, _, spin_at, type_at = jump.LAYOUT[game]
    data = bytearray(0xB00)
    struct.pack_into(">3f", data, jump.JUMP_VEC, 0.0, -down, 0.0)  # gravity points down
    struct.pack_into(">H", data, jump.JUMP_TIMER, timer)
    struct.pack_into(">H", data, spin_at, spin)
    struct.pack_into(">I", data, type_at, kind)
    struct.pack_into(">I", data, flag_at, (1 << (31 - 0x13)) if hold else 0)
    return bytes(data)


def trace(folder, game, frames):
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"game": game}))
    with (folder / "frames.jsonl").open("w") as stream:
        for i in range(len(frames)):
            stream.write(json.dumps({"frame": i, "grounded": False, "gravity": DOWN.tolist()}) + "\n")
    np.savez(folder / "mario_bytes.npz", frames=np.arange(len(frames)),
             raw=np.stack([np.frombuffer(f, np.uint8) for f in frames]))
    return folder


class PetariJumpTest(unittest.TestCase):
    def test_gravity_is_halved_while_held_and_after_the_apex(self):
        game = "RMGE01"
        prev = jump.state(raw(game, -10.0, 3, 0), game)
        self.assertAlmostEqual(jump.predict(prev, jump.state(raw(game, 0, 4, 0), game), DOWN), -8.2)
        held = jump.state(raw(game, 0, 4, 0, hold=True), game)
        self.assertAlmostEqual(jump.predict(prev, held, DOWN), -9.1)
        falling = jump.state(raw(game, 2.0, 3, 0), game)
        self.assertAlmostEqual(jump.predict(falling, jump.state(raw(game, 0, 4, 0), game), DOWN), 2.9)
        fast = jump.state(raw(game, 34.5, 3, 0), game)
        self.assertEqual(jump.predict(fast, jump.state(raw(game, 0, 4, 0), game), DOWN), 35.0)

    def test_galaxy_two_layout_and_the_spin_jump(self):
        game = "SB4E01"
        prev = jump.state(raw(game, -6.0, 2, 8, spin=1), game)
        now = jump.state(raw(game, 0, 3, 8, spin=1), game)
        self.assertAlmostEqual(jump.predict(prev, now, DOWN), -5.75)
        tornado = jump.state(raw(game, 0, 3, 8, spin=0), game)
        self.assertIsNone(jump.predict(prev, tornado, DOWN))

    def test_check_counts_exact_frames(self):
        game = "RMGE01"
        frames = [raw(game, -15.0 + 0.95 * i, i + 1, 5) for i in range(6)]  # rising, not digital
        frames.append(raw(game, 0.0, 7, 5))  # off the rule
        with tempfile.TemporaryDirectory() as tmp:
            result = jump.check(trace(Path(tmp) / "t", game, frames))
        self.assertEqual((result["checked"], result["exact"]), (6, 5))
        self.assertEqual(result["misses"][0]["frame"], 6)


if __name__ == "__main__":
    unittest.main()
