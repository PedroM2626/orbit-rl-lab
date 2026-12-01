"""Record Super Mario 64 DS player moves from the game itself in DeSmuME, frame by frame.

Needs py-desmume (the environment of the author's mario64ds-rl project has it), your own
USA Rev 1 ROM and a savestate that leaves Mario idle on the flat floor at the end of The
Princess's Secret Slide. An optional second savestate at the entrance of Tick Tock Clock
adds a long fall. The files are copied to a temporary folder; nothing else is written
beside the output.

  python tools/measure_sm64ds.py --rom ROM --state STATE [--fall-state STATE] --output FILE

The game moves at 30 Hz, two emulated frames each. Sample k is Mario's position after the
first emulated frame of control k, whose buttons are `buttons[k]`: in `keys`, B jumps, Y
runs and c crouches (the R shoulder button); `pad` holds the direction pad's U, D, L and
R, used as UL (the run), DR (back) and U (the fall). Positions are in game units, read from the RAM address that mario64ds-rl found.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

POSITION = (0x0217F714, 0x0217F718, 0x0217F71C)
# R is the pad's right, so crouch, on the R shoulder button, is written c.
CROUCH = "c"


def pad(direction="", *buttons):
    return {"pad": direction, "keys": "".join(buttons)}


def script(*parts):
    """[(controls, buttons), ...] as one entry per control."""
    return [entry for count, entry in parts for _ in range(count)]


RUNNING = pad("UL", "Y")
RUNNING_JUMP = pad("UL", "Y", "B")
SCRIPTS = {
    "walk": script((45, pad("UL")), (25, pad())),
    "run": script((42, RUNNING), (40, pad())),
    "jump_tap": script((1, pad("", "B")), (45, pad())),
    "jump_hold4": script((4, pad("", "B")), (45, pad())),
    "jump_hold10": script((10, pad("", "B")), (45, pad())),
    "jump_hold40": script((40, pad("", "B")), (20, pad())),
    "walk_jump": script((20, pad("UL")), (15, pad("UL", "B")), (14, pad("UL"))),
    "run_jump": script((40, RUNNING), (20, RUNNING_JUMP), (14, RUNNING)),
    "run_jump_release": script((40, RUNNING), (6, RUNNING_JUMP), (40, pad())),
    "run_jump_let_go": script((40, RUNNING), (14, RUNNING_JUMP), (40, pad())),
    "backflip": script((8, pad("", CROUCH)), (30, pad("", CROUCH, "B")), (30, pad())),
    "long_jump": script((40, RUNNING), (2, pad("UL", "Y", CROUCH)), (6, pad("UL", "Y", CROUCH, "B")),
                        (30, RUNNING)),
    "side_flip": script((40, RUNNING), (3, pad("DR", "Y")), (30, pad("DR", "Y", "B")), (12, pad("DR", "Y"))),
    "ground_pound": script((8, pad("", "B")), (3, pad()), (3, pad("", CROUCH)), (50, pad())),
}
# A run-up shorter than the full one keeps three jumps on the floor.
TRIPLE_RUN_UP, TRIPLE_CONTROLS = 22, 172
TRIPLE_DELAYS = (2, 5, 8, 12)
FALL = script((150, pad("U")))


class Game:
    def __init__(self, rom, states, folder):
        from desmume.controls import Keys, keymask
        from desmume.emulator import DeSmuME

        self.keymask = keymask
        self.keys = {"U": Keys.KEY_UP, "D": Keys.KEY_DOWN, "L": Keys.KEY_LEFT, "R": Keys.KEY_RIGHT,
                     "B": Keys.KEY_B, "Y": Keys.KEY_Y, CROUCH: Keys.KEY_R}
        self.states = {}
        for name, source in states.items():
            self.states[name] = str(Path(shutil.copy(source, folder / f"state-{name}.dst")))
        self.emulator = DeSmuME()
        self.emulator.open(str(shutil.copy(rom, folder / "game.nds")))
        self.emulator.volume_set(0)

    def position(self):
        values = [self.emulator.memory.read(a, a, 4, False) for a in POSITION]
        return [(v - (1 << 32) if v >= 1 << 31 else v) / 4096 for v in values]

    def record(self, state, count, decide):
        """decide(k, samples) gives the buttons of control k from the positions so far."""
        self.emulator.savestate.load_file(self.states[state])
        for key in self.keys.values():
            self.emulator.input.keypad_rm_key(self.keymask(key))
        for _ in range(30):
            self.emulator.cycle()
        start = self.position()
        held, buttons, samples = set(), [], []
        for control in range(count):
            entry = decide(control, samples)
            wanted = set(entry["pad"]) | set(entry["keys"])
            for emulated in range(2):
                for name in wanted - held:
                    self.emulator.input.keypad_add_key(self.keymask(self.keys[name]))
                for name in held - wanted:
                    self.emulator.input.keypad_rm_key(self.keymask(self.keys[name]))
                held = wanted
                self.emulator.cycle()
                if emulated == 0:
                    samples.append(self.position())
            buttons.append(entry)
        return {"start": start, "buttons": buttons, "samples": samples}

    def replay(self, state, entries):
        return self.record(state, len(entries), lambda control, _: entries[control])

    def jump_chain(self, delay):
        """Run, jump, and press jump again `delay` controls after each landing."""
        status = {"jumps": 0, "landed": None, "press": 0, "air": False, "ground": None}

        def decide(control, samples):
            if samples:
                ground = status["ground"] = samples[0][1] if status["ground"] is None else status["ground"]
                if samples[-1][1] - ground > 1:
                    status["air"] = True
                elif status["air"]:
                    status.update(air=False, landed=control)
            if control == TRIPLE_RUN_UP:
                status.update(jumps=1, press=14)
            if status["landed"] is not None and status["jumps"] < 3 and control == status["landed"] + delay:
                status.update(jumps=status["jumps"] + 1, press=14, landed=None)
            if status["press"] > 0:
                status["press"] -= 1
                return RUNNING_JUMP
            return RUNNING

        return self.record("flat", TRIPLE_CONTROLS, decide)


def measure(game, falls):
    moves = {name: game.replay("flat", entries) for name, entries in SCRIPTS.items()}
    for delay in TRIPLE_DELAYS:
        moves[f"triple_delay{delay}"] = game.jump_chain(delay)
    if falls:
        moves["fall"] = game.replay("fall", FALL)
    return moves


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="Idle on the flat floor after the secret slide")
    parser.add_argument("--fall-state", type=Path, help="At the entrance of Tick Tock Clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    states = {"flat": args.state, **({"fall": args.fall_state} if args.fall_state else {})}
    with TemporaryDirectory(prefix="mario-rl-sm64ds-", ignore_cleanup_errors=True) as folder:
        game = Game(args.rom, states, Path(folder))
        moves = measure(game, args.fall_state)
        again = measure(game, args.fall_state)
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    report = {"kind": "sm64ds_player_moves_from_the_game", "units": "game units per 30 Hz control",
              "emulator": "py-desmume", "rom_sha256": digest(args.rom),
              "state_sha256": {name: digest(path) for name, path in states.items()},
              "second_run_identical": moves == again, "moves": moves}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(moves)} moves; second run identical: {report['second_run_identical']}", flush=True)


if __name__ == "__main__":
    main()
