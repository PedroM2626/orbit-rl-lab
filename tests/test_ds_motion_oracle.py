"""The Super Mario 64 DS ground, air and wall rules against controls recorded from the game."""
import json
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from ds_motion_oracle import AIR, FALL_HEIGHT, STANDING, Mario, atan2, cosine, s16
from measure_sm64ds_motion import CHARACTERS, DROPS, SETS

FOLLOWED = {"Wait", "Walk", "TurnAround", "Crouch", "Crawl", "Jump", "LongJump", "SideFlip", "BackFlip", "Fall", "Land",
            "OnWall", "WallSlide", "WallJump", "Hurt", "ButtSlide", "StomachSlide", "SlideKickRecover", "SlopeJump", "Spin"}
# Moves of each character the simulator's own test repeats: those the characters do their own way.
REPEATED = {"ground": ("run",), "air": ("stand_jump_hold", "run_jump_hold", "run_jump_tap", "double_jump", "triple_jump",
                                      "long_jump", "backflip", "backflip_pad", "side_flip", "crawl_jump"),
            "walls": ("wall_slide", "wall_jump", "wall_jump_high", "wall_rising", "wall_push"),
            "slopes": ("jump", "steep_jump", "butt_jump"), "drops": ("drop_jump",)}
# Grabbing a ledge is not ported: a move is followed up to the control before it.
LEDGE = "0x210710c"
# The walking animation: an `OnWall` sample still showing it was taken before the new state's init ran.
WALKING = 63
# The walls of the flat floor, by the heading of their normals: where Mario's centre stops against each.
FACING_SOUTH, FACING_EAST = -32768, 16384
SOUTH_STOP, EAST_STOP, RADIUS = 6323 * 4096, -7362 * 4096, 50 * 4096
# The bits of the collision flags that say a floor or a wall holds Mario.
FLOOR, WALL = 1, 2
# The collision flags of a ceiling.
CEILING = 0xC


def gaps(name, row):
    """How far Mario's centre is from each wall of the flat floor along its normal; the clock's are not charted."""
    if name in ("clock", "slopes"):
        return {}
    return {FACING_SOUTH: SOUTH_STOP + RADIUS - row["z"], FACING_EAST: row["x"] - EAST_STOP + RADIUS}


def ahead(name, row, face):
    """How far along `face` a wall stands, or None."""
    found = [(gap << 12) // along for angle, gap in gaps(name, row).items()
             if (along := cosine(s16(face - angle - 0x8000))) > 0]
    return min(found) if found else None


def wall_met(name, row):
    """The wall the collision of a sample met, as (heading of its normal, gap), or None."""
    if not row["collision"] & WALL:
        return None
    angle = atan2(row["wall_x"], row["wall_z"])
    return angle, gaps(name, row).get(angle, RADIUS)


def floor(row):
    """The floor the collision of a sample left: normal, class, whether it holds Mario and how far below it is."""
    return ((row["normal_x"], row["normal_y"], row["normal_z"]), row["floor_class"], bool(row["collision"] & FLOOR),
            row["y"] - row["ground"])


def settled(samples):
    """The samples, with the ones read while the game was still at work given the contact of the one before: below the
    floor with nothing holding him (a character loading an animation takes the game longer)."""
    out = []
    for row in samples:
        if out and not row["collision"] and row["y"] < row["ground"]:
            row = {**row, **{key: out[-1][key] for key in ("collision", "y", "rise")}}
        out.append(row)
    return out


def compare(name, part, move, character=0):
    """(controls compared, first difference or None); a move is followed up to a ledge or a state not ported."""
    start, samples = move["start"], settled(move["samples"])
    mario = Mario(heading=start["heading"], face=start["face"], character=character)
    compared = 0
    for k in range(part["lag"], len(samples)):
        row, before = samples[k], samples[k - 1] if k else start
        # A slide course's floor is not ported.
        if row.get("slide_type") or row["state"] not in FOLLOWED or k + 1 < len(samples) and samples[k + 1]["state"] == LEDGE:
            break
        # Floors, ledges and where exactly they hold him, within 0.01, are the collision's: between jumps the
        # port takes from the game whether Mario is on one, and how far above. On the ramps it takes it always.
        ramps = name == "slopes"
        mario.ground(*floor(before))
        mario.ceiling = bool(before["collision"] & CEILING)
        mario.lands = bool(row["collision"] & FLOOR) if ramps else None
        if mario.state not in AIR or ramps and before["collision"] & FLOOR:
            mario.airborne = not before["collision"] & FLOOR
            # A knockdown in the air keeps the speed its bounce gave it.
            if mario.state != "Hurt" or not mario.airborne:
                mario.rise = before["rise"]
        height = before["y"] - before["ground"] if mario.airborne else STANDING
        if mario.state not in AIR or not mario.airborne or ramps:
            mario.height = height
        if "drop" in move and k == move["drop"][0]:
            mario.height += move["drop"][1] * 4096
        was = mario.height
        reach = ahead(name, before, mario.face)
        mario.ahead = 1 << 30 if reach is None else reach
        # A control brakes on the floor class the one before left.
        mario.control(move["buttons"][k - part["lag"]], row["stick"], before["floor_class"])
        risen = mario.height - was
        wall = wall_met(name, row)
        mario.ground(*floor(row))
        if wall:
            mario.airborne = not row["collision"] & FLOOR
            mario.collide(True, *wall)
        else:
            mario.collide(False)
        port = (mario.state, mario.speed, mario.heading, mario.face,
                *((mario.rise, risen) if mario.airborne else ()))
        game = (row["state"], row["speed"], row["heading"], row["face"],
                *((row["rise"], row["y"] - before["y"] - ("drop" in move and k == move["drop"][0]) *
                   move.get("drop", (0, 0))[1] * 4096) if mario.airborne else ()))
        compared += 1
        if row["state"] == "OnWall" and row["animation"] == WALKING:
            port, game = port[:1], game[:1]
        if port != game:
            return compared, (k, move["buttons"][k], port, game)
    return compared, None


FIXTURE = ROOT / "tests/fixtures/ds_motion_controls.json"


def underfoot(row):
    """The floor of a sample as the simulator's test takes it: class, normal and how far below Mario it is."""
    normal, floor_class, _, drop = floor(row)
    return [floor_class, *normal, drop]


def controls(record, characters):
    """The followed controls with what the game's collision left before each, for the simulator's own test: all of
    Mario's and each other character's `REPEATED`."""
    moves = {}
    followed = [("", 0, name, move_name, part, move) for name, part in record["sets"].items()
                for move_name, move in part["moves"].items()]
    followed += [(f"{who} ", number, name, move_name, characters["characters"][who][name],
                  characters["characters"][who][name]["moves"][move_name])
                 for who, number in CHARACTERS.items() for name, names in REPEATED.items() for move_name in names]
    for who, character, name, move_name, part, move in followed:
        start, samples = move["start"], settled(move["samples"])
        count, _ = compare(name, part, move, character)
        rows = []
        for k in range(part["lag"], part["lag"] + count):
            row, before = samples[k], samples[k - 1] if k else start
            grounded = bool(before["collision"] & FLOOR)
            high = not grounded and before["y"] - before["ground"] >= FALL_HEIGHT
            # Off the floor for a single control after standing up, the game keeps a vertical speed of zero:
            # that is the collision's, as `compare` takes it.
            flies = not row["collision"] & FLOOR and (row["state"] in AIR or not grounded)
            reach = ahead(name, before, before["face"])
            wall = wall_met(name, row)
            rows.append([move["buttons"][k - part["lag"]], row["stick"], underfoot(before), grounded, high,
                         row["state"], row["speed"], row["heading"], row["face"],
                         row["rise"] if flies else None, reach, wall and list(wall),
                         not row["collision"] & FLOOR,
                         row["state"] == "OnWall" and row["animation"] == WALKING, underfoot(row),
                         # On a ramp the collision leaves the vertical speed, as `compare` takes it.
                         before["rise"] if name == "slopes" and grounded else None])
        moves[f"{who}{name} {move_name}"] = {"heading": start["heading"], "face": start["face"],
                                            "character": character, "controls": rows}
    return json.dumps(moves, separators=(",", ":")) + chr(10)


class DsMotionOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(name):
            with ZipFile(ROOT / "benchmarks/sources" / name) as archive:
                return json.loads(archive.read("recordings.json"))

        cls.record = read("ds_motion_20261204.zip")
        cls.characters = read("ds_motion_characters_20261204.zip")

    def test_the_record_has_every_script_and_repeats_exactly(self):
        self.assertTrue(self.record["second_run_identical"])
        self.assertEqual({move: (row["buttons"], *row["drop"]) for move, row in
                          self.record["sets"]["drops"]["moves"].items()}, DROPS)
        for name, (_, scripts, lag) in SETS.items():
            part = self.record["sets"][name]
            self.assertEqual(part["lag"], lag)
            self.assertEqual({move: row["buttons"] for move, row in part["moves"].items()}, scripts)

    def test_the_simulator_fixture_is_the_record(self):
        self.assertEqual(FIXTURE.read_text(encoding="utf-8"), controls(self.record, self.characters))

    def test_every_followed_control_matches_the_game_to_the_bit(self):
        total = 0
        for name, part in self.record["sets"].items():
            for move_name, move in part["moves"].items():
                with self.subTest(set=name, move=move_name):
                    compared, difference = compare(name, part, move)
                    self.assertIsNone(difference)
                    total += compared
        self.assertGreaterEqual(total, 8180)

    def test_every_followed_control_of_the_other_characters_matches_the_game_to_the_bit(self):
        self.assertTrue(self.characters["second_run_identical"])
        for who, number in CHARACTERS.items():
            total = 0
            for name, part in self.characters["characters"][who].items():
                if name in SETS:
                    self.assertEqual({move: row["buttons"] for move, row in part["moves"].items()}, SETS[name][1])
                for move_name, move in part["moves"].items():
                    with self.subTest(character=who, set=name, move=move_name):
                        compared, difference = compare(name, part, move, number)
                        self.assertIsNone(difference)
                        total += compared
            self.assertGreaterEqual(total, 7970)


if __name__ == "__main__":
    unittest.main()
