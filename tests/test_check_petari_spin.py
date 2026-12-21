import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_petari_spin as spin  # noqa: E402


class SpinRequest(unittest.TestCase):
    def test_an_isolated_press_shakes_for_a_third_of_a_second(self):
        held = [False] * 10 + [True] * 2 + [False] * 40
        frames = [i for i, on in enumerate(spin.shaking(held)) if on]
        self.assertTrue(10 < frames[0] < 15)
        self.assertTrue(12 < len(frames) < 20)
        self.assertLess(frames[-1], 35)

    def test_nothing_shakes_without_the_button(self):
        self.assertFalse(any(spin.shaking([False] * 200)))

    def test_only_the_start_of_a_shake_asks(self):
        shake = [False] * 5 + [True] * 10 + [False] * 5 + [True] * 3
        quiet = [0] * len(shake)
        self.assertEqual(spin.asked(shake, [False] * len(shake), quiet), [5, 20])

    def test_a_jump_just_before_the_shake_swallows_it(self):
        shake = [False] * 12 + [True] * 10 + [False] * 5
        jump = [i == 5 for i in range(len(shake))]
        self.assertEqual(spin.asked(shake, jump, [0] * len(shake)), [])
        early = [i == 1 for i in range(len(shake))]
        self.assertEqual(spin.asked(shake, early, [0] * len(shake)), [12])

    def test_a_shake_during_the_wait_deafens_the_next_one(self):
        shake = [False, False, True, True, False, False, True, True]
        no_jump = [False] * len(shake)
        self.assertEqual(spin.asked(shake, no_jump, [0] * 8), [2, 6])
        self.assertEqual(spin.asked(shake, no_jump, [40] * 8), [2])

    def test_a_trace_is_compared_with_the_counters_of_the_game(self):
        held = [False] * 10 + [True] * 2 + [False] * 30
        shake = spin.shaking(held)
        first = shake.index(True)
        # The spin on the floor starts its wait, so the flicker of the detector asks for no other.
        rows = [dict(keys=["spin"] if on else [], shaking=int(s), spin_asked=int(i == first),
                     spin_wait=max(spin.WAIT - (i - first), 0) if i >= first else 0)
                for i, (on, s) in enumerate(zip(held, shake))]
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "frames.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
            result = spin.check(folder)
        self.assertEqual((result["presses"], result["spins_asked"]), (1, 1))
        self.assertEqual(result["shake_frames_equal"], len(rows))
        self.assertEqual(result["from_game_shake"], dict(exact=1, extra=0))
        self.assertEqual(result["from_buttons"], dict(within_one_frame=1, extra=0))


if __name__ == "__main__":
    unittest.main()
