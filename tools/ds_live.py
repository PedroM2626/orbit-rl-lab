"""Live telemetry and control of Super Mario 64 DS in DeSmuME, in the format of dolphin_telemetry.

One step is one 30 Hz control, two emulated frames. Every value comes from the game's RAM.
The Tick Tock Clock mechanisms update together, so the turn of one rotating platform tells
the phase of all of them.

    python tools/ds_live.py ROM STATE policy_trace.jsonl reference.jsonl

replays the button log of an undelayed run and writes the telemetry of every control. Use the
environment of mario64ds-rl, which has py-desmume.
"""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

BUTTONS = ("LEFT", "RIGHT", "UP", "DOWN", "A", "B", "X", "Y", "L", "R")
KEYS = {"a": "LEFT", "d": "RIGHT", "w": "UP", "s": "DOWN", "jump": "B", "attack": "A", "run": "Y", "crouch": "R"}
# Found by comparing the wanted heading with the pad over a whole route: 60 of 60 samples agree.
CAMERA = 0x0209A7CC
COURSE = 0x02285238  # course being played
SPIN = 600  # 16-bit turn per control of the rotating platforms on the fast clock
CYCLE = 8192  # controls until their angle repeats exactly
HAND = 126.4  # controls: clock plus angle of the clock hand, which turns back once in 600
THROWER = 238  # Heave-Ho
THROWER_PHASES = {0x211EDA8: 0, 0x211EDC8: 1, 0x211ED98: 2, 0x211EDB8: 3}  # wander, chase, grab, pause
AMP = 266  # actor number of the electric ball. It circles only while Mario is near
STAR, DEATH = "0x210734c", "0x2107244"  # Mario's states while he takes a star and while he dies
GOAL, GOAL_REACH = (23.0, 70.0, 23.0), 5.0  # where he takes the star at the top, metres. Other places share the state


def outcome(state, course, star):
    """(dead, complete). The game leaves the course after a death too, so a star must come first."""
    left = course != 14
    return state == DEATH or left and not star, left and star


def clock(pitch):
    """Controls since the mechanisms started, modulo CYCLE, from a platform's pitch."""
    return (pitch % 65536) // 8 * pow(SPIN // 8, -1, CYCLE) % CYCLE


def unwrapped(clock, hand):
    """The same clock beyond CYCLE. The hand does not repeat with the platforms, so its angle tells the turn."""
    place = hand % 65536 / 65536 * 600
    return min((clock + CYCLE * n for n in range(8)), key=lambda c: abs((place + c - HAND + 300) % 600 - 300))


def coming_yaw(yaw, before):
    """The camera by which the game reads the pad in the next step. It goes on turning until then: 1.5 steps ahead of
    what is read here fits recorded jumps best. A cut to another view is not a turn."""
    turn = 0 if before is None else (yaw - before + 32768) % 65536 - 32768
    return yaw + (1.5 * turn if abs(turn) < 2000 else 0)


class Live:
    """One emulator. A process can hold only one."""

    def __init__(self, rom, state, folder=None, render=False):
        import measure_sm64ds_clock as clocks
        from measure_sm64ds_motion import FIELDS, Game
        from compare_sm64ds_course import HIDDEN
        from desmume.controls import Keys
        FIELDS.update(HIDDEN)

        self.folder = Path(folder or tempfile.mkdtemp(prefix="ds_live_"))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.game = Game(rom, {"entry": state}, self.folder)
        self.game.keys = {name: getattr(Keys, "KEY_" + name) for name in BUTTONS}
        self.emulator = self.game.emulator
        self.render = render
        self.clocks = clocks
        self.load(self.game.states["entry"])
        if self.read(clocks.SETTING, 1, False) != 1:
            raise ValueError("Expected the fast clock")
        self.actors = self.find_actors()
        self.platform = next(a for kind, a in self.actors if kind == "platform")
        self.thwomp = next(a for kind, a in self.actors if kind == "thwomp")
        self.hand = next(a for kind, a in self.actors if kind == "hand")
        self.elevators = [a for kind, a in self.actors if kind == "elevator"]
        self.amps = [a for kind, a in self.actors if kind == "amp"]
        self.thrower = next(a for kind, a in self.actors if kind == "thrower")
        self.actors = [(kind, a) for kind, a in self.actors if kind not in ("amp", "thrower")]

    def read(self, address, size, signed=False):
        return int.from_bytes(bytes(self.emulator.memory.unsigned[address:address + size]), "little", signed=signed)

    def find_actors(self):
        node = self.clocks.GEAR + 0x28
        while self.read(node, 4):
            node = self.read(node, 4)
        actors = []
        while node:
            actor = self.read(node + 8, 4)
            number = self.read(actor + 0xC, 2)
            kind = {AMP: "amp", THROWER: "thrower"}.get(number) or self.clocks.KINDS.get(number)
            if kind:
                actors.append((kind, actor))
            node = self.read(node + 4, 4)
        return actors

    def load(self, path):
        self.star, self.turned = False, None
        self.loaded = str(path)
        self.emulator.savestate.load_file(self.loaded)
        self.game.hold(())

    # The names of the Dolphin bridge, so that its tools can drive this emulator too.
    def load_slot(self, slot):
        self.load(self.loaded if slot == 9 else self.game.states["entry"])

    def load_state(self, path):
        self.load(path)

    def save_state(self, path):
        self.emulator.savestate.save_file(str(path))

    def release(self):
        self.game.hold(())

    def close(self):
        self.emulator.destroy()

    def advance(self, keys=(), frames=2):
        self.game.hold({KEYS.get(k, k) for k in keys})
        for _ in range(frames):
            if not self.render:
                self.emulator.skip_next_frame()
            self.emulator.cycle()

    def observe(self):
        player = self.game.player()
        grounded = bool(player["collision"] & 1)
        heading = player["heading"] * math.tau / 65536
        speed = player["speed"] / 4096 / 2  # a step is two frames, velocities are per frame
        rise = 0. if grounded else player["rise"] / 4096 / 2
        yaw = self.read(CAMERA, 2, True)
        camera = coming_yaw(yaw, self.turned) * math.tau / 65536
        self.turned = yaw
        position = [player[k] / 4096 for k in "xyz"]
        self.star |= player["state"] == STAR and math.dist([v / 100 for v in position], GOAL) < GOAL_REACH
        dead, complete = outcome(player["state"], self.read(COURSE, 4), self.star)
        return dict(stage="ttc", scenario=4, position=position,
                    velocity=[speed * math.sin(heading), rise, speed * math.cos(heading)],
                    gravity=[0., -1., 0.],
                    camera=[[math.cos(camera), 0., -math.sin(camera)], [0., 1., 0.],
                            [math.sin(camera), 0., math.cos(camera)]],
                    grounded=grounded, state=player["state"], heading=player["heading"],
                    speed=player["speed"] / 4096, walk_timer=player["timer"], yaw=self.read(CAMERA, 2, True),
                    clock=unwrapped(clock(self.read(self.platform + 0x8C, 2)), self.read(self.hand + 142, 2)),
                    # The Thwomp draws part of its cycle at random, so its own state is read.
                    thwomp=[self.read(self.thwomp + 0x398, 4), self.read(self.thwomp + 0x39E, 1)],
                    lifts=[self.lift(a) for a in self.elevators],
                    amps=[self.read(a + 0x94, 2) for a in self.amps],  # place on the circle, 65536 to a turn
                    # What the simulator needs to stand exactly where the game does (`BatchEnv.follow_ds`).
                    player=player, thwomp_state=self.thwomp_state(), thrower_state=self.thrower_state(),
                    dead=dead or position[1] < -5500, complete=complete, health=None)

    def thwomp_state(self):
        """Height over its home, speed, state, timer and hold, as `BatchEnv.set_ds_thwomp` takes them."""
        row = {n: self.read(self.thwomp + o, s, sg) for n, o, s, sg in self.clocks.FIELDS["thwomp"]}
        return [row["y"] - row["ground"], row["speed"], row["state"], row["timer"], row["hold"]]

    def thrower_state(self):
        """Position, yaw, target yaw, turn rate, phase and timer, as `BatchEnv.set_ds_thrower` takes them."""
        a = self.thrower
        return [*(self.read(a + o, 4, True) for o in (0x5C, 0x60, 0x64)), self.read(a + 0x8E, 2, True),
                self.read(a + 0x420, 2, True), self.read(a + 0x422, 2, True), THROWER_PHASES[self.read(a + 0x3FC, 4)],
                self.read(a + 0x100, 2)]

    def lift(self, actor):
        """Height of an elevator in metres, metres per control, lowest and highest place."""
        row = {n: self.read(actor + o, s, sg) for n, o, s, sg in self.clocks.FIELDS["elevator"]}
        return [round(row[n] / 409600, 4) for n in ("y", "rate", "low", "high")]

    def mechanisms(self):
        rows = []
        for kind, actor in self.actors:
            row = {n: self.read(actor + o, s, sg) for n, o, s, sg in self.clocks.FIELDS[kind]}
            row.update(kind=kind, position=[self.read(actor + o, 4, True) / 4096 for o in (0x5C, 0x60, 0x64)])
            rows.append(row)
        return rows


def open_live(folder=None, render=False):
    """The local game and the Tick Tock Clock entry state. DS_STATE gives another place for the state."""
    root = Path(__file__).resolve().parents[1]
    name = "Super Mario 64 DS (USA) (Rev 1)"
    state = os.environ.get("DS_STATE", f"D:/mario64ds-rl/data/{name}.ds8")
    return Live(root / f"roms/{name}.nds", state, folder, render)


def replay(rom, state, trace, output):
    live = Live(rom, state)
    names = {1 << i: n for i, n in enumerate(BUTTONS)}
    letters = {v: k for k, v in KEYS.items()}
    with Path(trace).open() as source, Path(output).open("x") as stream:
        print(json.dumps(dict(keys=[], **live.observe(), mechanisms=live.mechanisms())), file=stream)
        for line in source:
            record = json.loads(line)
            if record.get("delay"):
                raise ValueError("Use an undelayed policy log")
            for half in (record["masks"][:2], record["masks"][2:]):
                if half[0] != half[1]:
                    raise ValueError("The log changes buttons within a control")
                keys = [letters.get(n, n) for bit, n in names.items() if half[0] & bit]
                live.advance(keys)
                print(json.dumps(dict(keys=keys, **live.observe(), mechanisms=live.mechanisms())), file=stream)
            here = live.observe()["position"]
            if math.dist(here, record["position"]) > 0.001:
                raise ValueError(f"Replay diverged at decision {record['step']}")
        print("complete", live.observe()["complete"])


if __name__ == "__main__":
    replay(*sys.argv[1:5])
