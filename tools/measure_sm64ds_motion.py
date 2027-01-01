"""Record Super Mario 64 DS walking, turning, jumping, landing, walls and slopes in DeSmuME, with every control's state.

Needs py-desmume, your own USA Rev 1 ROM and two savestates: Mario idle on the flat floor at the end of The
Princess's Secret Slide (open towards the upper left) and idle at the entrance of Tick Tock Clock. The files are
copied to a temporary folder; nothing else is written beside the output.

  python tools/measure_sm64ds_motion.py --rom ROM --state STATE --clock-state STATE --output FILE.zip [--characters]

A control is 1/30 s, two emulated frames, and the sample is the player after the first of them. Buttons: U, D, L
and R the directional pad, Y run, B jump, c crouch (the R shoulder button). The fields are daPly_c's, as raw
integers: positions and speeds in fx32 (4096 is a game unit), angles in 16-bit turns. `stick` is the wanted
heading (mDesiredAngleY, the pad turned by the camera). At the clock entrance the pad reaches the player one
control later than at the slide.

The slopes are two static ramps of the clock, of 19.4 and 28 degrees: Mario is put above them, and the floor class of
their collision surface (CLPS entry 9, bits 12 to 14) is written in RAM to try every class on them.

With --characters the same scripts are recorded as Luigi, Wario and Yoshi instead: the player's character is written
in RAM and the game's own change of character loads the new one, after which the state is saved for the moves.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# daPly_c, 0x5c below the position that mario64ds-rl found.
PLAYER = 0x0217F714 - 0x5C
# name: (offset, bytes, signed)
FIELDS = {"x": (0x5C, 4, True), "y": (0x60, 4, True), "z": (0x64, 4, True), "face": (0x8E, 2, True),
          "heading": (0x94, 2, True), "speed": (0x98, 4, True), "gravity": (0x9C, 4, True),
          "terminal": (0xA0, 4, True), "rise": (0xA8, 4, True), "state": (0x370, 4, False),
          "wall_x": (0x560, 4, True), "wall_z": (0x568, 4, True), "animation": (0x63C, 4, False),
          "ground": (0x644, 4, True), "floor_class": (0x658, 4, False), "peak": (0x684, 4, True),
          "timer": (0x6A4, 2, False), "combo": (0x6A8, 2, False), "crouch_timer": (0x6B0, 2, False),
          "flags": (0x6CE, 2, False), "stick": (0x6D2, 2, True), "stage": (0x6E1, 1, False),
          "collision": (0x6E9, 1, False), "normal_x": (0x554, 4, True), "normal_y": (0x558, 4, True),
          "normal_z": (0x55C, 4, True), "floor_angle": (0x69A, 2, True), "walk_timer": (0x6B8, 2, False),
          # Set while the collision holds a slide course's floor, which turns and walls treat their own way.
          "slide_type": (0x70E, 1, False)}
# The state records of this ROM's overlay 2, named after the St_*_Main of the decompilation they run.
STATES = {0x21071B4: "Hurt", 0x210725C: "Walk", 0x2107274: "Wait", 0x21072A4: "TurnAround", 0x21072BC: "Jump",
          0x21072D4: "Fall", 0x2107304: "SideFlip", 0x21074CC: "WallSlide", 0x2107544: "Land",
          0x2107604: "Crouch", 0x2107634: "Crawl", 0x210764C: "BackFlip",
          0x210767C: "LongJump", 0x210755C: "OnWall", 0x21074FC: "WallJump", 0x2107454: "ButtSlide",
          0x210743C: "StomachSlide", 0x210731C: "SlideKickRecover", 0x2107514: "SlopeJump",
          0x2107574: "Spin"}
CHARACTERS = {"luigi": 1, "wario": 2, "yoshi": 3}
# daPly_c: the character, the one it was and the one it becomes, and the phase of a change.
CHARACTER, PREVIOUS, NEXT, CHANGE = 0x6D9, 0x6DC, 0x6DD, 0x73C
# Where the clock's collision classes are in RAM, eight bytes an entry.
CLASSES = 0x02109494


def script(*parts):
    """[(controls, buttons), ...] as one entry per control."""
    return [buttons for count, buttons in parts for _ in range(count)]


GROUND = {
    "walk": script((30, "UL"), (25, "")),
    "run": script((42, "ULY"), (35, "")),
    "run_turn45": script((20, "ULY"), (30, "UY"), (15, "")),
    "run_turn90": script((20, "ULY"), (14, "URY"), (14, "UY"), (15, "")),
    "run_turnaround": script((30, "ULY"), (40, "DRY"), (15, "")),
    "slow_turnaround": script((8, "ULY"), (30, "DRY"), (15, "")),
    "walk_turnaround": script((20, "UL"), (30, "DR"), (10, "")),
    "run_drop_y": script((36, "ULY"), (30, "UL"), (10, "")),
    "run_short_stop": script((12, "ULY"), (20, ""), (12, "ULY"), (3, ""), (10, "ULY"), (20, "")),
    "stand_turn": script((1, "DR"), (12, ""), (1, "L"), (12, ""), (4, "UL"), (20, "")),
    "turnaround_release": script((34, "ULY"), (3, "DRY"), (30, "")),
    "turnaround_aside": script((34, "ULY"), (4, "DRY"), (20, "URY"), (15, "")),
}
RUN = (22, "ULY")
AIR = {
    "stand_jump_hold": script((3, ""), (24, "B"), (15, "")),
    "stand_jump_tap": script((3, ""), (2, "B"), (30, "")),
    "stand_jump_forward": script((3, ""), (1, "UL"), (22, "ULB"), (12, "UL"), (20, "")),
    "stand_land_pad": script((3, ""), (2, "B"), (24, ""), (20, "UL")),
    "run_jump_hold": script(RUN, (24, "ULYB"), (14, "ULY"), (20, "")),
    "run_jump_tap": script(RUN, (2, "ULYB"), (26, "ULY"), (20, "")),
    "run_jump_no_pad": script(RUN, (24, "B"), (35, "")),
    "run_jump_back": script(RUN, (4, "ULYB"), (22, "DRB"), (10, "DR"), (15, "")),
    "run_jump_side": script(RUN, (4, "ULYB"), (22, "URB"), (10, "UR"), (15, "")),
    "run_jump_half": script(RUN, (4, "ULYB"), (22, "UB"), (10, "U"), (15, "")),
    "double_jump": script((14, "ULY"), (16, "ULYB"), (8, "ULY"), (3, "ULY"), (20, "ULYB"), (30, "")),
    "double_jump_wait": script((14, "ULY"), (16, "ULYB"), (11, "ULY"), (20, "ULYB"), (45, "")),
    "triple_jump": script((14, "ULY"), (16, "ULYB"), (11, "ULY"), (20, "ULYB"), (15, "ULY"), (24, "ULYB"), (40, "")),
    "jump_buffer": script(RUN, (4, "ULYB"), (11, "ULY"), (20, "ULYB"), (20, "ULY")),
    "jump_early": script(RUN, (4, "ULYB"), (6, "ULY"), (20, "ULYB"), (20, "ULY")),
    "long_jump": script((22, "ULY"), (1, "ULYc"), (1, "ULYcB"), (30, "ULYB"), (30, "")),
    "long_jump_release": script((22, "ULY"), (1, "ULYc"), (1, "ULYcB"), (40, "")),
    "long_jump_wait": script((22, "ULY"), (1, "ULYc"), (1, "ULYcB"), (23, "ULYB"), (45, "")),
    "long_jump_chain": script((22, "ULY"), (1, "ULYc"), (1, "ULYcB"), (23, "ULY"), (6, "ULYc"), (4, "ULYcB"),
                              (30, "ULY")),
    "backflip": script((3, ""), (4, "c"), (2, "cB"), (30, "B"), (20, "")),
    "backflip_wait": script((3, ""), (4, "c"), (2, "cB"), (30, "B"), (55, "")),
    "backflip_pad": script((3, ""), (4, "c"), (2, "cB"), (14, "ULB"), (14, "DRB"), (8, ""), (14, "UL")),
    "side_flip": script((32, "ULY"), (3, "DRY"), (28, "DRYB"), (12, "DR"), (20, "")),
    "side_flip_release": script((32, "ULY"), (3, "DRY"), (3, "DRYB"), (45, "")),
    "long_jump_at_once": script((22, "ULY"), (4, "ULYcB"), (40, "ULY")),
    "backflip_at_once": script((3, ""), (4, "cB"), (50, "")),
    # Long enough for Luigi's spinning fall to land.
    "backflip_fall": script((3, ""), (4, "c"), (2, "cB"), (140, "")),
    "backflip_fall_held": script((3, ""), (4, "c"), (2, "cB"), (150, "B"), (30, "")),
    "backflip_fall_pad": script((3, ""), (4, "c"), (2, "cB"), (34, ""), (90, "U"), (30, "")),
    "crouch_run": script((22, "ULY"), (60, "c"), (30, "")),
    "crouch_walk": script((10, "UL"), (60, "c"), (30, "")),
    "crouch_steer": script((22, "ULY"), (14, "ULc"), (14, "URc"), (12, "DRc"), (30, "")),
    "crouch_then_jump": script((22, "ULY"), (14, "ULYc"), (3, "ULYcB"), (45, "ULY")),
    "jump_from_crouch": script((3, ""), (20, "c"), (12, ""), (3, "B"), (45, "")),
    "crawl": script((3, ""), (20, "c"), (36, "ULc"), (20, "c"), (24, "ULc"), (30, "")),
    "crawl_turn": script((3, ""), (12, "c"), (30, "ULc"), (16, "URc"), (16, "Uc"), (30, "")),
    "crawl_stand_up": script((3, ""), (12, "c"), (30, "ULc"), (40, "UL"), (20, "")),
    "crawl_jump": script((3, ""), (12, "c"), (30, "ULc"), (3, "ULcB"), (40, "UL"), (20, "")),
    "crawl_at_once": script((3, ""), (2, "c"), (36, "ULc"), (6, "c"), (20, "ULc"), (30, "")),
}
# Into the wall past the end of the flat floor, which faces -z at 6323 units.
WALLS = {
    "wall_slide": script((66, "ULY"), (40, "ULYB"), (20, "ULY")),
    "wall_slide_low": script((52, "ULY"), (40, "ULYB"), (20, "ULY")),
    "wall_jump": script((52, "ULY"), (27, "ULYB"), (1, "ULY"), (40, "ULYB"), (30, "ULY")),
    "wall_jump_high": script((66, "ULY"), (19, "ULYB"), (1, "ULY"), (40, "ULYB"), (30, "ULY")),
    "wall_jump_late": script((66, "ULY"), (23, "ULYB"), (1, "ULY"), (40, "ULYB"), (30, "ULY")),
    "wall_jump_steer": script((52, "ULY"), (27, "ULYB"), (1, "ULY"), (16, "DRYB"), (14, "URY"), (30, "")),
    "wall_rising": script((73, "ULY"), (30, "ULYB"), (30, "")),
    "wall_bonk": script((56, "ULY"), (1, "ULYc"), (1, "ULYcB"), (20, "ULYB"), (110, ""), (20, "ULY")),
    "wall_push": script((48, "ULY"), (30, "ULY"), (10, "URY"), (10, "UY"), (30, "")),
    "wall_push_back": script((48, "ULY"), (30, "ULY"), (20, "DRY"), (20, "")),
    "wall_walk": script((105, "UL"), (30, "UL"), (20, "")),
    "wall_jump_from_push": script((44, "ULY"), (26, "ULYB"), (16, "ULY"), (1, "ULYB"), (30, "URYB"), (30, "")),
}
# Mario is lifted this many units on the control given, which makes him fall.
DROPS = {
    "stand_drop": (script((60, "")), 3, 200),
    "run_drop": (script((22, "ULY"), (40, "ULY"), (20, "")), 20, 150),
    "run_drop_release": (script((22, "ULY"), (60, "")), 20, 150),
    "small_drop": (script((22, "ULY"), (20, "ULY")), 20, 30),
    "drop_jump": (script((22, "ULY"), (6, "ULY"), (8, "ULYB"), (30, "ULY")), 20, 150),
}
CLOCK = {
    "walk": script((14, "UL"), (16, "")),
    "run_release": script((20, "ULY"), (30, "")),
    "run_turnaround": script((18, "ULY"), (34, "DRY"), (8, "")),
    "walk_turnaround": script((14, "UL"), (24, "DR"), (8, "")),
    "run_turn90": script((14, "ULY"), (20, "URY"), (10, "")),
    "run_drop_y": script((20, "ULY"), (12, "UL"), (14, "")),
    "crouch_run": script((12, "ULY"), (40, "c"), (20, "")),
    "crouch_steer": script((12, "ULY"), (14, "ULc"), (14, "URc"), (14, "DRc"), (10, "")),
    "fall_off": script((14, "ULY"), (20, "URY"), (12, "")),
}
# Above the 19.4 degree ramp (it rises towards -z), the 28 degree one and the flat floor before the first.
TOP, MIDDLE, SIDE, BOTTOM = (-1833, -1040, -400), (-1833, -1200, 0), (-1899, -1090, -214), (-1833, -1420, 750)
STEEP_TOP, STEEP_FOOT, STEEP_MIDDLE = (1250, 5420, -380), (1250, 5000, 380), (1250, 5300, -200)
DOWN, UP = 0, -32768


def slope(at, facing, floor_class, *keys, then=None, lift=None):
    """A move on a ramp: where Mario is put, how he faces (None leaves him), the ramps' class and when it changes
    (`then`: control and class), and a lift in the air (`lift`: control and units)."""
    return {"at": at, "facing": facing, "class": floor_class, "then": then, "lift": lift, "keys": script(*keys)}


SLOPES = {
    "walk_class0": slope(SIDE, None, 0, (6, ""), (40, "U"), (20, "")),
    "walk_class3": slope(SIDE, None, 3, (6, ""), (30, "U"), (12, "")),
    "run_up": slope(STEEP_FOOT, UP, 0, (4, ""), (40, "URY"), (10, "")),
    "run_down": slope(STEEP_TOP, DOWN, 0, (4, ""), (40, "DLY"), (10, "")),
    "turnaround": slope(TOP, DOWN, 0, (4, ""), (20, "DLY"), (20, "URY"), (20, "")),
    "jump": slope(MIDDLE, UP, 0, (4, ""), (12, "URY"), (20, "URYB"), (20, "URY")),
    "walk_up_slide": slope(BOTTOM, UP, 4, (8, ""), (40, "URY"), (20, "")),
    "walk_down_slide": slope((-1833, -950, -760), DOWN, 4, (8, ""), (24, "DLY"), (20, "")),
    "steep_jump": slope(BOTTOM, UP, 4, (8, ""), (18, "URY"), (3, "URYB"), (30, "URY")),
    "stomach_from_wait": slope(SIDE, None, 4, (30, "")),
    "stomach_after_landing": slope((-1833, -1260, 400), UP, 4, (50, ""), (1, "B"), (30, "")),
    "stomach_stand": slope(TOP, UP, 4, (110, ""), then=(8, 0)),
    "stomach_recover": slope(TOP, UP, 4, (20, ""), (4, "B"), (40, ""), then=(8, 0)),
    "stomach_press": slope(TOP, UP, 4, (5, ""), (2, "B"), (5, ""), (2, "B"), (16, "")),
    "butt_jump": slope(TOP, DOWN, 4, (7, ""), (31, "B"), (20, "")),
    "butt_early_jump": slope(TOP, DOWN, 4, (2, ""), (1, "B"), (2, ""), (1, "B"), (2, ""), (1, "B"), (30, "")),
    "butt_steer": slope(TOP, DOWN, 4, (4, ""), (10, "R"), (10, "UR"), (20, "")),
    "butt_airborne": slope(TOP, DOWN, 4, (10, ""), (6, "U"), (6, "D"), (6, "L"), (20, ""), lift=(8, 250)),
    "butt_stand": slope(TOP, DOWN, 4, (110, ""), then=(8, 0)),
    "butt_steep": slope(STEEP_MIDDLE, DOWN, 3, (30, ""), (20, "ULY"), (60, ""), then=(24, 0)),
    "crouch_slide": slope(TOP, DOWN, 0, (4, ""), (12, "DLY"), (30, "c"), (10, "")),
    "crouch_butt": slope(STEEP_FOOT, UP, 0, (4, ""), (36, "c"), then=(14, 3)),
    "crawl_class0": slope(MIDDLE, UP, 0, (3, ""), (12, "c"), (30, "URc"), (10, "")),
    "crawl_class3": slope(MIDDLE, UP, 3, (3, ""), (12, "c"), (30, "URc"), (10, "")),
}
# set: (savestate, scripts, controls the pad takes to reach the player)
SETS = {"ground": ("flat", GROUND, 0), "air": ("flat", AIR, 0), "walls": ("flat", WALLS, 0), "clock": ("clock", CLOCK, 1),
        "slopes": ("clock", {name: move["keys"] for name, move in SLOPES.items()}, 1)}


class Game:
    def __init__(self, rom, states, folder):
        from desmume.controls import Keys, keymask
        from desmume.emulator import DeSmuME

        self.keymask = keymask
        self.keys = {"U": Keys.KEY_UP, "D": Keys.KEY_DOWN, "L": Keys.KEY_LEFT, "R": Keys.KEY_RIGHT,
                     "B": Keys.KEY_B, "A": Keys.KEY_A, "Y": Keys.KEY_Y, "c": Keys.KEY_R}
        self.base = {name: str(Path(shutil.copy(source, folder / f"state-{name}.dst")))
                     for name, source in states.items()}
        self.states = dict(self.base)
        self.emulator = DeSmuME()
        self.emulator.open(str(shutil.copy(rom, folder / "game.nds")))
        self.emulator.volume_set(0)

    def read(self, offset, size, signed):
        address = PLAYER + offset
        value = self.emulator.memory.read(address, address, size, False)
        if isinstance(value, (bytes, bytearray, list)):
            value = int.from_bytes(bytes(value), "little")
        return value - (1 << size * 8) if signed and value >= 1 << (size * 8 - 1) else value

    def player(self):
        row = {name: self.read(*field) for name, field in FIELDS.items()}
        row["state"] = STATES.get(row["state"], hex(row["state"]))
        row["animation"] >>= 2
        return row

    def hold(self, wanted):
        for name, key in self.keys.items():
            if name in wanted:
                self.emulator.input.keypad_add_key(self.keymask(key))
            else:
                self.emulator.input.keypad_rm_key(self.keymask(key))

    def poke(self, address, value, size):
        for i, byte in enumerate((value & (1 << size * 8) - 1).to_bytes(size, "little")):
            self.emulator.memory.write(address + i, address + i, 1, [byte])

    def reclass(self, floor_class):
        """Give the ramps' collision entry another floor class."""
        address = CLASSES + 9 * 8
        word = self.emulator.memory.read(address, address, 4, False)
        if isinstance(word, (bytes, bytearray, list)):
            word = int.from_bytes(bytes(word), "little")
        self.poke(address, word & ~0x7000 | floor_class << 12, 4)

    def place(self, move):
        self.reclass(move["class"])
        for name, units in zip("xyz", move["at"]):
            self.poke(PLAYER + FIELDS[name][0], units * 4096, 4)
        if move["facing"] is not None:
            for name in ("face", "heading"):
                self.poke(PLAYER + FIELDS[name][0], move["facing"], 2)

    def lift(self, units):
        self.poke(PLAYER + FIELDS["y"][0], self.read(*FIELDS["y"]) + units * 4096, 4)

    def become(self, character, folder):
        """Saves every state again with the player changed into `character` by the game itself."""
        for name, source in self.base.items():
            self.emulator.savestate.load_file(source)
            self.hold("")
            for _ in range(10):
                self.emulator.cycle()
            for offset, value, size in ((PREVIOUS, self.read(CHARACTER, 1, False), 1), (NEXT, character, 1),
                                        (CHARACTER, character, 1), (CHANGE, 1, 2)):
                self.poke(PLAYER + offset, value, size)
            frames = 0
            while self.read(CHANGE, 2, False) and frames < 600:
                self.emulator.cycle()
                frames += 1
            # An even number of frames, so that a control still starts on the frame it did.
            for _ in range(30 + frames % 2):
                self.emulator.cycle()
            # `param1`, which the movement reads, is the new character's once the change is over.
            if self.read(CHANGE, 2, False) or self.read(0x008, 4, False) != character:
                raise RuntimeError(f"the player did not change into character {character}")
            target = str(folder / f"state-{name}-{character}.dst")
            self.emulator.savestate.save_file(target)
            self.states[name] = target

    def record(self, state, entries, drop=None, ramp=None):
        self.emulator.savestate.load_file(self.states[state])
        self.hold("")
        for _ in range(30):
            self.emulator.cycle()
        if ramp:
            self.place(ramp)
            drop = ramp["lift"]
        start, samples = self.player(), []
        for control, buttons in enumerate(entries):
            if ramp and ramp["then"] and control == ramp["then"][0]:
                self.reclass(ramp["then"][1])
            if drop and control == drop[0]:
                self.lift(drop[1])
            self.hold(buttons)
            self.emulator.cycle()
            samples.append(self.player())
            self.emulator.cycle()
        return {"start": start, "buttons": entries, "samples": samples, **({"drop": list(drop)} if drop else {})}


def measure(game):
    sets = {name: {"lag": lag, "moves": {move: game.record(state, entries,
                                                         ramp=SLOPES[move] if name == "slopes" else None)
                                       for move, entries in scripts.items()}}
            for name, (state, scripts, lag) in SETS.items()}
    sets["drops"] = {"lag": 0, "moves": {move: game.record("flat", entries, (at, units))
                                         for move, (entries, at, units) in DROPS.items()}}
    return sets


def write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        info = ZipInfo("recordings.json", date_time=(2026, 12, 4, 0, 0, 0))
        archive.writestr(info, json.dumps(report, separators=(",", ":")) + "\n", ZIP_DEFLATED, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="Idle on the flat floor after the secret slide")
    parser.add_argument("--clock-state", type=Path, required=True, help="Idle at the entrance of Tick Tock Clock")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--characters", action="store_true", help="Record Luigi, Wario and Yoshi instead of Mario")
    args = parser.parse_args()
    states = {"flat": args.state, "clock": args.clock_state}
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="mario-rl-sm64ds-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, states, Path(folder))
        if args.characters:
            runs = [{}, {}]
            for name, character in CHARACTERS.items():
                game.become(character, Path(folder))
                for run in runs:
                    run[name] = measure(game)
                    print(f"{name} recorded", flush=True)
            first, again = runs
        else:
            first, again = measure(game), measure(game)
    report = {"kind": f"sm64ds_{'character' if args.characters else 'player'}_motion_from_the_game",
              "emulator": "py-desmume", "rom_sha256": digest(args.rom),
              "state_sha256": {name: digest(path) for name, path in states.items()},
              "second_run_identical": first == again, "characters" if args.characters else "sets": first}
    write(args.output, report)
    parts = [part for one in first.values() for part in one.values()] if args.characters else first.values()
    count = sum(len(move["samples"]) for part in parts for move in part["moves"].values())
    print(f"{count} controls; second run identical: {report['second_run_identical']}", flush=True)


if __name__ == "__main__":
    main()
