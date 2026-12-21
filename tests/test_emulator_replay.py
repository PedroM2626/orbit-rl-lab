"""Tests for retail replay acceptance without ROMs or emulators."""
import unittest

from tools.replay_emulator_demo import evaluate


class EmulatorReplayTest(unittest.TestCase):
    def test_launch_checkpoint_is_not_victory(self):
        row = dict(position=[40990, 28657, 132540], stage="KoopaBattleVs3Galaxy",
                   scenario=1, dead=False, grounded=True, complete=False)
        reference = [dict(zip("xyz", row["position"]))]
        result = evaluate("center", [row], reference)
        self.assertTrue(result["launch_checkpoint_reached"])
        self.assertFalse(result["game_complete"])
        for change in (dict(dead=True), dict(grounded=False), dict(scenario=2)):
            self.assertFalse(evaluate("center", [dict(row, **change)], reference)["launch_checkpoint_reached"])

    def test_ds_rounding_and_neutral_tail(self):
        row = dict(position=[1.0004, 2.0004, 3.0004], complete=False)
        end = dict(row, keys=[0]*4, complete=True)
        ref = [dict(x=1, y=2, z=3)]
        result = evaluate("ttc", [row, end], ref)
        self.assertTrue(result["trajectory_matches"])
        self.assertEqual(result["neutral_tail"], 1)
        self.assertFalse(evaluate("twisty", [row], ref)["trajectory_matches"])
        with self.assertRaises(ValueError):
            evaluate("ttc", [row, dict(end, keys=[0, 1, 0, 0])], ref)
        with self.assertRaises(ValueError):
            evaluate("ttc", [row], ref * 2)
        with self.assertRaises(ValueError):
            evaluate("ttc", [dict(row, position=[1, 2, float("nan")])], ref)

class ResetCalibrationTest(unittest.TestCase):
    def test_wait_for_floor_and_respect_clock(self):
        from tools.calibrate_emulator_start import align_start

        class Falling:
            def __init__(self):
                self.frame = 0

            def step(self, action):
                assert action.shape == (1, 5) and not action.any()
                self.frame += 1

            def state(self):
                return dict(position=[1, 2.4501, 3], grounded=self.frame >= 4)

        self.assertEqual(align_start(Falling(), [100, 200, 300])["steps"], 4)
        self.assertEqual(align_start(Falling(), [100, 200, 300], minimum_steps=7)["steps"], 7)
        with self.assertRaises(ValueError):
            align_start(Falling(), [0, 200, 300])

    def test_center_finish_duration(self):
        import json
        from tools.replay_emulator_demo import FINISH
        finish = json.loads(FINISH.read_text())
        self.assertEqual(finish["frames_per_decision"], 2)
        self.assertEqual(sum(n for n, _ in finish["segments"]), 8647)
