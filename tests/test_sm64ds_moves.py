"""The recorded Super Mario 64 DS moves and the vertical rule that explains their jumps."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

try:
    from compare_sm64ds_moves import FLIGHTS, check_rule, flights
    READY = True
except ImportError:  # NumPy is optional
    READY = False


@unittest.skipUnless(READY, "needs NumPy")
class SecondGameMovesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((ROOT / "benchmarks/ds_player_moves_20261201.json").read_text(encoding="utf-8"))

    def test_the_record_covers_every_move_and_repeats_exactly(self):
        self.assertTrue(self.record["second_run_identical"])
        self.assertLessEqual(set(FLIGHTS), set(self.record["moves"]))
        for move in self.record["moves"].values():
            self.assertEqual(len(move["buttons"]), len(move["samples"]))

    def test_the_vertical_rule_gives_every_jump_not_started_against_a_wall(self):
        rows = check_rule(self.record["moves"])
        checked = [row for row in rows if "left_out" not in row]
        self.assertEqual((len(checked), len(rows)), (22, 23))
        for row in checked:
            self.assertLess(row["max_height_error"], 0.05, row)

    def test_letting_go_of_the_button_cuts_a_single_jump_short(self):
        apexes = {}
        for name in ("jump_tap", "jump_hold4", "jump_hold40"):
            _, heights = flights(self.record["moves"][name])
            apexes[name] = max(heights)
        self.assertLess(apexes["jump_tap"], apexes["jump_hold4"])
        self.assertLess(apexes["jump_hold4"], apexes["jump_hold40"])


@unittest.skipUnless(READY, "needs NumPy")
class SecondGameResponsesTests(unittest.TestCase):
    """The measured responses reproduce the recorded moves in the native simulator."""

    @classmethod
    def setUpClass(cls):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        from compare_sm64ds_moves import compare_simulator
        from mario_rl.env import NativeError, _find_library

        try:
            library = _find_library(None)
        except FileNotFoundError:
            raise unittest.SkipTest("needs the native library")
        record = json.loads((ROOT / "benchmarks/ds_player_moves_20261201.json").read_text(encoding="utf-8"))
        try:
            cls.rows = {row["move"]: row for row in compare_simulator(record["moves"], library, responses=True)}
        except NativeError:
            raise unittest.SkipTest("the native library is older than the DS responses; rebuild it")

    def test_walk_and_run_follow_the_recorded_speed_control_by_control(self):
        for name in ("walk", "run"):
            self.assertLess(self.rows[name]["speed_rmse"], 0.05, name)

    def test_every_jump_reaches_the_recorded_height(self):
        moves = ("jump_tap", "jump_hold4", "jump_hold10", "jump_hold40", "run_jump", "run_jump_release",
                 "run_jump_let_go", "backflip", "side_flip", "long_jump", "triple_delay2", "triple_delay5")
        for name in moves:
            game, simulator = self.rows[name]["game"]["highest"], self.rows[name]["simulator"]["highest"]
            self.assertLess(abs(game - simulator), 0.2, name)

    def test_running_jumps_keep_the_recorded_speed_through_the_landing(self):
        for name in ("run_jump", "run_jump_release", "run_jump_let_go", "backflip"):
            self.assertLess(self.rows[name]["speed_rmse"], 0.2, name)


if __name__ == "__main__":
    unittest.main()
