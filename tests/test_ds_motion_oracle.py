"""The Super Mario 64 DS ground and air rules against controls recorded from the game."""
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from ds_motion_oracle import AIR, FALL_HEIGHT, STANDING, Mario
from measure_sm64ds_motion import DROPS, SETS

FOLLOWED = {"Wait", "Walk", "TurnAround", "Crouch", "Crawl", "Jump", "LongJump", "SideFlip", "BackFlip", "Fall", "Land"}
# The bits of the collision flags that say a floor or a wall holds Mario.
FLOOR, WALL = 1, 2


def compare(part, move):
    """(controls compared, first difference or None); a move is followed up to a wall or a state not ported."""
    start, samples = move["start"], move["samples"]
    mario = Mario(heading=start["heading"], face=start["face"])
    compared = 0
    for k in range(part["lag"], len(samples)):
        row, before = samples[k], samples[k - 1] if k else start
        if row["state"] not in FOLLOWED or row["collision"] & WALL:
            break
        # Floors, ledges and where exactly they hold him, within 0.01, are the collision's: between jumps the
        # port takes from the game whether Mario is on one, and how far above.
        if mario.state not in AIR:
            mario.airborne, mario.rise = not before["collision"] & FLOOR, before["rise"]
        height = before["y"] - before["ground"] if mario.airborne else STANDING
        if mario.state not in AIR or not mario.airborne:
            mario.height = height
        if "drop" in move and k == move["drop"][0]:
            mario.height += move["drop"][1] * 4096
        was = mario.height
        # A control brakes on the floor class the one before left.
        mario.control(move["buttons"][k - part["lag"]], row["stick"], before["floor_class"])
        port = (mario.state, mario.speed, mario.heading, mario.face,
                *((mario.rise, mario.height - was) if mario.airborne else ()))
        game = (row["state"], row["speed"], row["heading"], row["face"],
                *((row["rise"], row["y"] - before["y"] - ("drop" in move and k == move["drop"][0]) *
                   move.get("drop", (0, 0))[1] * 4096) if mario.airborne else ()))
        compared += 1
        if port != game:
            return compared, (k, move["buttons"][k], port, game)
    return compared, None


FIXTURE = ROOT / "tests/fixtures/ds_motion_controls.json"


def controls(record):
    """The followed controls with what the game's collision left before each, for the simulator's own test."""
    moves = {}
    for name, part in record["sets"].items():
        for move_name, move in part["moves"].items():
            start, samples = move["start"], move["samples"]
            count, _ = compare(part, move)
            rows = []
            for k in range(part["lag"], part["lag"] + count):
                row, before = samples[k], samples[k - 1] if k else start
                grounded = bool(before["collision"] & FLOOR)
                high = not grounded and before["y"] - before["ground"] >= FALL_HEIGHT
                # Off the floor for a single control after standing up, the game keeps a vertical speed of zero:
                # that is the collision's, as `compare` takes it.
                flies = not row["collision"] & FLOOR and (row["state"] in AIR or not grounded)
                rows.append([move["buttons"][k - part["lag"]], row["stick"], before["floor_class"], grounded, high,
                             row["state"], row["speed"], row["heading"], row["face"],
                             row["rise"] if flies else None])
            moves[f"{name} {move_name}"] = {"heading": start["heading"], "face": start["face"], "controls": rows}
    return json.dumps(moves, separators=(",", ":")) + chr(10)


class DsMotionOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ZipFile(ROOT / "benchmarks/sources/ds_motion_20261204.zip") as archive:
            cls.record = json.loads(archive.read("recordings.json"))

    def test_the_record_has_every_script_and_repeats_exactly(self):
        self.assertTrue(self.record["second_run_identical"])
        self.assertEqual({move: (row["buttons"], *row["drop"]) for move, row in
                          self.record["sets"]["drops"]["moves"].items()}, DROPS)
        for name, (_, scripts, lag) in SETS.items():
            part = self.record["sets"][name]
            self.assertEqual(part["lag"], lag)
            self.assertEqual({move: row["buttons"] for move, row in part["moves"].items()}, scripts)

    def test_the_simulator_fixture_is_the_record(self):
        self.assertEqual(FIXTURE.read_text(encoding="utf-8"), controls(self.record))

    def test_every_followed_control_matches_the_game_to_the_bit(self):
        total = 0
        for name, part in self.record["sets"].items():
            for move_name, move in part["moves"].items():
                with self.subTest(set=name, move=move_name):
                    compared, difference = compare(part, move)
                    self.assertIsNone(difference)
                    total += compared
        self.assertGreaterEqual(total, 4400)


if __name__ == "__main__":
    unittest.main()
