"""Read-only Mario velocity, gravity and camera from Dolphin RAM.

Field offsets follow the LiveActor layout (position, rotation, scale, velocity,
gravity). The camera addresses were found by scanning both games for the
orthonormal view matrix that follows Mario on all three courses. Mario keeps his
own gravity in Galaxy 1: the LiveActor field stays downward on walls and planets.

Run as a script with the smg-rl environment, it replays a recorded button sequence
and writes the full telemetry of the route.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

VIEW_MATRIX = {"RMGE01": 0x805F7C20, "SB4E01": 0x80728700}
MARIO_GRAVITY = {"RMGE01": 0x240}  # from the actor, found by scanning a walk across walls
# The last conveyor of Sweet Sweet starts when Mario comes near, so the scene clock does
# not tell its phase. These are its pieces: three of one kind, then three of the other.
BELT_CLASS = 0x80588980
BELTS = {"BeltConveyerExGalaxy": (0x811C2124, 0x811C2B8C, 0x811C3544, 0x811DC8E4, 0x811DD2E8, 0x811DDCA4)}
# Mechanisms of the last course stop while their part of the level sleeps or the camera does not
# show them, so the scene clock does not tell their angle. The game's own vectors do. Each entry
# is the address of one vector that turns with the object (valid from the local entry state), the
# bytes between its components, the world axis and the degrees per simulator step.
TURNING = {"KoopaBattleVs3Galaxy": (
    (0x814BF4C4, 16, (-0.9375, -0.0338, 0.3463), 0.4),  # 0 to 10: rotating platforms
    (0x8147BE7C, 16, (-0.9935, -0.1130, -0.0133), 0.7),
    (0x815902F0, 16, (-0.0915, 0.1507, -0.9843), 0.36),
    (0x8147CE88, 16, (0.9935, 0.1131, 0.0133), 0.4),
    (0x8147D740, 16, (-0.9935, -0.1130, -0.0133), 0.7),
    (0x8145793C, 16, (-0.2178, -0.9700, 0.1081), 0.6),
    (0x81458710, 16, (0.2178, 0.9700, -0.1081), 0.6),
    (0x81458F44, 16, (-0.2178, -0.9700, 0.1081), 0.6),
    (0x81459784, 16, (0.2178, 0.9700, -0.1081), 0.6),
    (0x81459FC4, 16, (-0.2178, -0.9700, 0.1081), 0.6),
    (0x8145A804, 16, (0.2178, 0.9700, -0.1081), 0.6),
    (0x81324738, 4, (-0.0475, 0.5166, -0.8549), 1.0),  # 11 to 16: fire bars
    (0x81312E50, 4, (0.5813, 0.2817, -0.7633), 1.6),
    (0x8132BFF0, 4, (0.9059, 0.4231, -0.0194), 1.0),
    (0x81337E70, 4, (0.6227, 0.7823, -0.0135), 1.6),
    (0x8133B430, 4, (0.3203, 0.9256, 0.2015), 1.6),
    (0x81283480, 4, (-0.4119, 0.1185, -0.9035), 2.0))}
# Every fire bar (`FireBar`, class at `FIRE_BAR_CLASS`): its place is at 0xC and the direction of its first stick at 0x94.
FIRE_BAR_CLASS = 0x8057FB2C
FIRE_BARS = {"KoopaBattleVs3Galaxy": tuple(a - 0x94 for a in (
    0x8127AE10, 0x8127F308, 0x81283480, 0x81287600, 0x8128B780, 0x8128F900, 0x81293A80, 0x81297C00, 0x8129BD80,
    0x8129FF00, 0x812A4080, 0x812A8200, 0x812AC380, 0x812B0500, 0x812B4680, 0x812B8800, 0x812BC980, 0x812C0B00,
    0x812C4C80, 0x812C8E00, 0x812CCF80, 0x812D1100, 0x812D5280, 0x812D9400, 0x812DD580, 0x812E0BD8, 0x812E4D10,
    0x812E7F04, 0x812EB0E4, 0x812EE2C4, 0x812F5CD0, 0x812F9290, 0x812FCF44, 0x81300124, 0x81307B30, 0x81312E50,
    0x81324738, 0x8132BFF0, 0x81337E70, 0x8133B430, 0x813400D0, 0x81347990))}
# Jets of steam (`LavaSteam`) and of lava (`LavaGeyser`): the class, the objects and the name of each state's class. The
# state is at 4 (now) or 8 (next) of the object that 0x50 points to, and the frames it has lasted at 0xC.
JETS = {"KoopaBattleVs3Galaxy": (
    (0x80583814, (0x81460794, 0x8146139C, 0x81461B90, 0x81462390),
     {0x805838CC: "wait", 0x805838BC: "switch", 0x805838AC: "burn", 0x8058389C: "end"}),
    (0x80583190, (0x814743FC, 0x814757C8, 0x81476A38, 0x81477CB8),
     {0x80583258: "switch", 0x80583248: "wait", 0x80583238: "sign", 0x80583228: "up", 0x80583218: "keep",
      0x80583208: "down"}))}
# Positions of objects that move back and forth: the Thwomp beside the stairs of lava steps.
MOVING = {"KoopaBattleVs3Galaxy": (0x814904C8,)}
# The Dry Bones, which walk toward Mario, and the enemies that come down the stairs.
ENEMIES = {"KoopaBattleVs3Galaxy": (0x81468D88, 0x8146BD1C, 0x8146EA3C, 0x8147177C, 0x8143BD0C,
                                    0x8143D8EC, 0x8143F22C, 0x81440B6C, 0x814424AC, 0x81443DEC,
                                    0x8144572C, 0x8144706C, 0x814489AC, 0x814969E4, 0x81497EB4)}
STICK = {"d": (1, 0), "a": (-1, 0), "w": (0, 1), "s": (0, -1)}


def observe(emulator):
    """Game state plus velocity (units per 60 Hz frame), gravity and camera axes."""
    if hasattr(emulator, "observe"):  # DeSmuME, from ds_live
        return emulator.observe()
    memory = emulator.memory
    state = memory.sample().to_dict()
    profile = memory.profile
    block = memory.reader.read_bytes(state["actor"] + profile.position_offset + 0x24, 24)
    values = struct.unpack(">6f", block)
    gravity = values[3:]
    if profile.game_id in MARIO_GRAVITY:
        gravity = struct.unpack(">3f", memory.reader.read_bytes(state["actor"] + MARIO_GRAVITY[profile.game_id], 12))
    view = struct.unpack(">12f", memory.reader.read_bytes(VIEW_MATRIX[profile.game_id], 48))
    state.update(velocity=values[:3], gravity=gravity, camera=[view[0:3], view[4:7], view[8:11]])
    if state["stage"] in BELTS:
        pieces = [memory.reader.read_bytes(a, 16) for a in BELTS[state["stage"]]]
        if all(struct.unpack(">I", b[:4])[0] == BELT_CLASS for b in pieces):
            state["belts"] = [round(struct.unpack(">f", b[12:])[0] / 100, 3) for b in pieces]
    if state["stage"] in TURNING:
        state["turning"] = [turned(components(memory.reader, a, stride), axis, speed)
                            for a, stride, axis, speed in TURNING[state["stage"]]]
        state["moving"] = [[round(x / 100, 3) for x in components(memory.reader, a, 4)]
                           for a in MOVING[state["stage"]]]
        actors = [struct.unpack(">3f24x3f", memory.reader.read_bytes(a + 12, 48)) for a in ENEMIES[state["stage"]]]
        state["enemies"] = [[x / 100 for x in values[:3]] for values in actors]
        state["enemy_speeds"] = [values[3:] for values in actors]  # units per frame
    if state["stage"] in FIRE_BARS:
        bars = [memory.reader.read_bytes(a, 0xA0) for a in FIRE_BARS[state["stage"]]]
        if all(struct.unpack(">I", b[:4])[0] == FIRE_BAR_CLASS for b in bars):
            state["fire_bars"] = [[round(x, 4) for x in struct.unpack(">3f", b[0xC:0x18]) + struct.unpack(">3f", b[0x94:])]
                                  for b in bars]
    if state["stage"] in JETS:
        jets = [jet(memory.reader, *kind) for kind in JETS[state["stage"]]]
        if all(jets):
            state["jets"] = sum(jets, [])
    return state


def jet(reader, kind, actors, names):
    """Where each jet of a class stands, its state and the frames it has lasted."""
    rows = []
    for address in actors:
        actor = reader.read_bytes(address, 0x54)
        if struct.unpack(">I", actor[:4])[0] != kind:
            return None
        _, now, following, step = struct.unpack(">3Ii", reader.read_bytes(struct.unpack(">I", actor[0x50:])[0], 16))
        name = names.get(struct.unpack(">I", reader.read_bytes(following or now, 4))[0])
        rows.append([round(x, 4) for x in struct.unpack(">3f", actor[0xC:0x18])] + [name, max(step, 0)])
    return rows


def components(reader, address, stride):
    """Three floats of the game, `stride` bytes apart."""
    values = struct.unpack(f">{2 * stride // 4 + 1}f", reader.read_bytes(address, 2 * stride + 4))
    return values[::stride // 4]


def turned(arm, axis, speed):
    """Simulator steps of rotation, up to a full turn, shown by a unit vector that turns with an object."""
    if not 0.98 < dot(arm, arm) < 1.02:
        return None  # nothing there
    least = min(range(3), key=lambda i: abs(axis[i]))
    side = unit(cross(axis, [float(i == least) for i in range(3)]))
    return round(math.degrees(math.atan2(dot(arm, cross(axis, side)), dot(arm, side))) % 360 / speed, 2)


# Simulator steps the mechanisms have already run when the scene frame counter is
# zero. Fitted on whole recorded routes with tools/route_physics.py.
PHASE_OFFSET = {"SecretAthleticGalaxy": 90, "BeltConveyerExGalaxy": 50, "KoopaBattleVs3Galaxy": 50}


def mechanism_phase(state):
    """Simulator steps since the mechanisms started, from the game's scene clock."""
    return state["scene_frame"] // 2 + PHASE_OFFSET[state["stage"]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(a):
    n = math.sqrt(dot(a, a))
    return tuple(x / n for x in a) if n > 1e-9 else (0., 0., 0.)


def ground_axes(state):
    """World directions of stick right and stick up on the plane normal to gravity."""
    up = unit([-g for g in state["gravity"]])
    right = state["camera"][0]
    right = unit([r - u * dot(right, up) for r, u in zip(right, up)])
    if right == (0., 0., 0.):
        return None
    return right, cross(up, right), up


def stick_vector(keys):
    x = sum(STICK[k][0] for k in keys if k in STICK)
    y = sum(STICK[k][1] for k in keys if k in STICK)
    n = math.hypot(x, y)
    return (x / n, y / n) if n else (0., 0.)


def world_direction(state, keys, across=1.):
    """World heading requested by the buttons, zero when the stick is released.

    A run in the Galaxy games takes a margin off the side of a slanted stick (mStickMarginX), which
    leaves `across` = 0.862 of it. Pass it where the simulator does not know the camera's view.
    """
    axes = ground_axes(state)
    x, y = stick_vector(keys)
    if x and y and across != 1.:
        n = math.hypot(x * across, y)
        x, y = x * across / n, y / n
    if axes is None or (x, y) == (0., 0.):
        return (0., 0., 0.)
    return tuple(x * r + y * f for r, f in zip(axes[0], axes[1]))


def record(course, source, output, states=()):
    """Replay the buttons of a trace from the entry state. Returns position mismatches and completion."""
    from dolphin_robustness import open_dolphin
    with Path(source).open() as stream:
        rows = [json.loads(line) for line in stream]
    from center_course import CenterCourse
    goal = CenterCourse() if course == "center" else None
    output.mkdir(parents=True, exist_ok=False)
    emulator, slot, _ = open_dolphin(course, output, 0)
    different = 0
    try:
        # A fresh start can be one frame off. Loading the slot again is exact.
        emulator.load_slot(slot)
        with (output / "trace.jsonl").open("w") as stream:
            for i, row in enumerate(rows):
                if i:
                    emulator.advance(tuple(row["keys"]))
                state = observe(emulator)
                different += list(state["position"]) != row["position"]
                success = goal.update(state) if goal else state["complete"]
                print(json.dumps(dict(keys=row["keys"], course_complete=success, **state)), file=stream)
                if i in states:
                    emulator.release()
                    emulator.save_state(output / f"{i}.state")
                if goal and success:
                    break
    finally:
        emulator.close()
    return i + 1, different, success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=("sweet-sweet", "twisty", "center"))
    parser.add_argument("source", type=Path, help="trace.jsonl with keys and positions")
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=int, nargs="*", default=(), help="Save a state after these decisions")
    args = parser.parse_args()
    steps, different, complete = record(args.course, args.source, args.output.resolve(), set(args.states))
    print(json.dumps(dict(course=args.course, decisions=steps - 1, position_mismatches=different, complete=complete)))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
