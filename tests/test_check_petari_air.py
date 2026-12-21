import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_petari_air as air  # noqa: E402
import check_petari_jump as jump  # noqa: E402

DOWN = np.array([0.0, -1.0, 0.0])
# Rows of a camera pitched down by 60 degrees that looks along -z: right, up and back.
S, C = np.sin(np.pi / 3), np.cos(np.pi / 3)
STEEP = [[1, 0, 0, 0], [0, C, -S, 0], [0, S, C, 0]]
LEVEL = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]


def frame(speed, timer, kind=0, down=1.0, stick=(0, 1, 1), carried=0, left=0, moved=(0, 0, 0)):
    """Mario's bytes in Galaxy 1's layout, flying along -z at `speed` units per frame."""
    flags, delay, spin, kind_at = jump.LAYOUT["RMGE01"]
    carried_at, left_at, _ = air.LAYOUT["RMGE01"]
    data = bytearray(0xB00)
    struct.pack_into(">3f", data, jump.JUMP_VEC, 0.0, -down, -speed)
    struct.pack_into(">H", data, jump.JUMP_TIMER, timer)
    struct.pack_into(">I", data, kind_at, kind)
    struct.pack_into(">3f", data, air.STICK, *stick)
    struct.pack_into(">3f", data, air.FRONT, 0.0, 0.0, -1.0)
    struct.pack_into(">3f", data, air.VELOCITY, *moved)
    struct.pack_into(">I", data, carried_at, carried << (31 - 0x17))
    struct.pack_into(">I", data, left_at, left)
    return bytes(data)


def step(speed, timer, floor=0, stick=(0, 1), **kwargs):
    prev, now = (air.state(frame(speed, t, **kwargs), "RMGE01") for t in (timer, timer + 1))
    out, lean = air.predict(prev, now, DOWN, np.array([stick[0], 0.0, -stick[1]], float), floor)
    return -out[2], lean


class PetariAirTest(unittest.TestCase):
    def test_speed_fades_after_the_first_frames_of_a_flight(self):
        self.assertAlmostEqual(step(10, 15)[0], 10 + 39 / 315)
        self.assertAlmostEqual(step(10, 16)[0], 9.8 + 39 / 316)
        self.assertAlmostEqual(step(10, 30, kind=5)[0], 10 + 39 / 330)
        self.assertAlmostEqual(step(10, 31, kind=5)[0], 9.9 + 39 / 331)

    def test_the_floor_that_carried_him_delays_it(self):
        self.assertAlmostEqual(step(10, 60, floor=7, carried=1, left=7)[0], 10 + 39 / 360)
        self.assertAlmostEqual(step(10, 60, floor=8, carried=1, left=7)[0], 9.8 + 39 / 360)

    def test_the_lean_belongs_to_the_fall(self):
        np.testing.assert_allclose(step(10, 5)[1], [0, 0, -1.95])
        np.testing.assert_allclose(step(10, 5, down=-1.0)[1], 0)

    def test_the_spin_jump_has_its_own_gain_and_cap(self):
        self.assertAlmostEqual(step(4, 5, kind=8)[0], 4 + 65 / 300)
        self.assertAlmostEqual(step(5.99, 5, kind=8)[0], 6)

    def test_galaxy_two_shortens_the_stick_by_the_pitch(self):
        ahead = np.array([0.0, 1.0, 1.0])
        one = air.stick_vector(ahead, STEEP, DOWN, "RMGE01")
        two = air.stick_vector(ahead, STEEP, DOWN, "SB4E01")
        np.testing.assert_allclose(one, [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(two, [0, 0, -S], atol=1e-12)
        for game in ("RMGE01", "SB4E01"):
            np.testing.assert_allclose(air.stick_vector(np.array([1.0, 0, 1]), STEEP, DOWN, game),
                                       [1, 0, 0], atol=1e-12)

    def test_check_counts_exact_frames(self):
        speeds = [10.0]
        for timer in range(1, 5):
            speeds.append(speeds[-1] + 39 / (timer + 300))
        speeds[-1] += 0.5  # off the rule
        frames = [frame(v, i + 1, moved=(0, 0, -(speeds[max(i - 1, 0)] + 1.95)))
                  for i, v in enumerate(speeds)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "summary.json").write_text(json.dumps({"game": "RMGE01"}))
            with (folder / "frames.jsonl").open("w") as stream:
                for i in range(len(frames)):
                    stream.write(json.dumps(dict(frame=i, grounded=False, gravity=DOWN.tolist(),
                                                 camera=LEVEL)) + "\n")
            np.savez(folder / "mario_bytes.npz", raw=np.stack([np.frombuffer(f, np.uint8) for f in frames]))
            result = air.check(folder)
        self.assertEqual((result["checked"], result["exact"], result["displacement_exact"]), (4, 3, 4))
        self.assertEqual(result["misses"][0]["frame"], 4)


if __name__ == "__main__":
    unittest.main()
