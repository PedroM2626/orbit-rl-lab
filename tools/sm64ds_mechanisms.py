"""Tick Tock Clock mechanism data read from the SM64DS Rev 1 overlays.

The clock mechanisms (``CT_MECHA*`` actors) keep their per-clock-setting speed/timer
tables in overlays 35 and 65. The public decompilation (tangosdev/sm64ds-decomp)
names those tables by address; the overlay *layout* matches this ROM revision
while the load address does not, so every table is located by an anchor: the RTTI
class-name strings, whose decompilation addresses are known. Two strings per
overlay must agree on the same base, and each table is range-checked (every
table has a stopped entry equal to zero). Nothing is read blindly.

The motion functions reproduce the decompiled actor state machines frame by frame
at the game's logic rate (30 frames per second; an evidence note is in
``FRAME_RATE_EVIDENCE``). They return exact rotations/speeds where the framework's
motion model can express them and explicit ``reference_approximation`` adapters
otherwise (stepped rotations, pistons, pendulum): the exact ROM parameters are
always kept next to the adapter.
"""
from __future__ import annotations

import math
import struct

from galaxy_formats import FormatError

FPS = 30.0
FRAME_RATE_EVIDENCE = ("objectdb.xml (Blue Coin Switch): parameter bits 8..15 are 1/3-second units at 30 FPS; "
                       "d_a_obj_bc_switch.cpp multiplies them by 10 frames. The second-hand cog turns 6 degrees "
                       "per tick (CT_MECHA10 step -1092).")
TAU = math.tau
CLOCKS = ("slow", "fast", "stopped")
RANDOM_CLOCKS = CLOCKS + ("random",)
# Setting 2 is the random clock: it draws from the level RNG and is only available as a source state machine.
CLOCK_SETTING = {"slow": 0, "fast": 1, "random": 2, "stopped": 3}

# (overlay anchor strings -> decompilation address of the string). Both must give the same base.
OVERLAY_ANCHORS = {
    "ov035": [(b"16daObjCtMecha10_c\0", 0x2112A90), (b"16daObjCtMecha11_c\0", 0x2112B94)],
    "ov065": [(b"16daObjCtMecha03_c\0", 0x211D0B4), (b"18daObjCtKaitendai_c\0", 0x211D344)],
}
# name -> (overlay, decompilation address, struct format, evidence)
TABLES = {
    "cog_step": ("ov035", 0x2111EF0, "<2h", "d_a_obj_ct_mecha10.cpp data_ov035_02111ef0"),
    "cog_dwell": ("ov035", 0x2111EF4, "<8h", "d_a_obj_ct_mecha10.cpp data_ov035_02111ef4[state][setting]"),
    "platform_spin_step": ("ov035", 0x2112B80, "<4h", "d_a_obj_ct_mecha11.cpp data_ov035_02112b80[setting]"),
    "pendulum_accel": ("ov065", 0x211C0B0, "<4h", "d_a_obj_ct_mecha03.cpp data_ov065_0211c0b0[setting]"),
    "belt_speed": ("ov065", 0x211C0B8, "<4i", "d_a_obj_ct_mecha04.cpp data_ov065_0211c0b8[setting]"),
    "bar_wait": ("ov065", 0x211C0C8, "<4h", "d_a_obj_ct_mecha05.cpp data_ov065_0211c0c8[setting]"),
    "gear_speed": ("ov065", 0x211D334, "<2h", "d_a_obj_ct_kaitendai.cpp data_ov065_0211d334 (200, 400)"),
    "elevator_speed": ("ov065", 0x211D520, "<4i", "d_a_obj_ct_mecha09.cpp data_ov065_0211d520[setting]"),
    "block_wait": ("ov065", 0x211CFA4, "<4B", "d_a_obj_ct_rotate_block.cpp data_ov065_0211cfa4[setting]"),
    "block_step": ("ov065", 0x211CFA8, "<2h", "d_a_obj_ct_rotate_block.cpp data_ov065_0211cfa8[variant]"),
}
# Entries at the stopped setting (index 3) must be zero; the gear table only has settings 0/1.
STOPPED_ZERO = {"cog_dwell": (3, 7), "platform_spin_step": (3,), "pendulum_accel": (3,), "belt_speed": (3,),
                "bar_wait": (3,), "elevator_speed": (3,), "block_wait": (3,)}
# CLPS blocks of the mechanisms that name them directly (decompilation addresses inside overlay 35).
MECHANISM_CLPS = {"CT_MECHA03": 0x2112198, "CT_MECHA09": 0x2112118, "CT_MECHA10": 0x21121D8,
                  "CT_MECHA11": 0x2112238, "CT_MECHA05": 0x2112258}
# Other actors read a model/KCL/CLPS row in overlay 65. These addresses name the
# CLPS pointer in each row selected by the actor.
MECHANISM_CLPS_POINTERS = {"CT_MECHA01": 0x211CFD8, "CT_MECHA04L": 0x211D19C,
                           "CT_MECHA04S": 0x211D1A8, "CT_MECHA06": 0x211D364}
# KCL load scale (20.12): 0x1000 = 1.0, 0x199 = 0.1, from each actor's InitResources SetFile call.
KCL_SCALE = {"CT_MECHA01": 1.0, "CT_MECHA03": 1.0, "CT_MECHA04L": 0x199 / 0x1000, "CT_MECHA04S": 0x199 / 0x1000,
             "CT_MECHA05": 0x199 / 0x1000, "CT_MECHA06": 0x199 / 0x1000, "CT_MECHA09": 1.0, "CT_MECHA10": 1.0,
             "CT_MECHA11": 1.0}
ASSET_FOLDERS = {"CT_MECHA01": "ct_mecha_obj01", "CT_MECHA03": "ct_mecha_obj03", "CT_MECHA04L": "ct_mecha_obj04l",
                 "CT_MECHA04S": "ct_mecha_obj04s", "CT_MECHA05": "ct_mecha_obj05", "CT_MECHA06": "ct_mecha_obj06",
                 "CT_MECHA09": "ct_mecha_obj09", "CT_MECHA10": "ct_mecha_obj10", "CT_MECHA11": "ct_mecha_obj11"}
# Overlay whose constant pool must contain the asset's internal file ids (cross-check of the association).
ASSET_OWNER = {"CT_MECHA10": "ov035", "CT_MECHA11": "ov035"}
VISUAL_ONLY = {"CT_MECHA12L": "ct_mecha_obj12l", "CT_MECHA12S": "ct_mecha_obj12s"}  # model only, no .kcl in the ROM


def find_overlay_base(overlays, key):
    """Return (overlay id, decompilation base address) agreed by every anchor string."""
    found = []
    for overlay_id, data in overlays.items():
        bases = set()
        for text, address in OVERLAY_ANCHORS[key]:
            at = data.find(text)
            if at < 0 or data.find(text, at + 1) >= 0:
                bases = None
                break
            bases.add(address - at)
        if bases is not None and len(bases) == 1:
            found.append((overlay_id, bases.pop()))
    if len(found) != 1:
        raise FormatError(f"Mechanism overlay {key} located {len(found)} times; refusing to guess")
    return found[0]


def read_tables(overlays):
    """Read every mechanism table; ``overlays`` maps overlay id -> decoded bytes."""
    located = {key: find_overlay_base(overlays, key) for key in OVERLAY_ANCHORS}
    tables = {}
    for name, (key, address, fmt, evidence) in TABLES.items():
        overlay_id, base = located[key]
        offset = address - base
        data = overlays[overlay_id]
        if not 0 <= offset <= len(data) - struct.calcsize(fmt):
            raise FormatError(f"Mechanism table {name} falls outside overlay {overlay_id}")
        tables[name] = list(struct.unpack_from(fmt, data, offset))
    for name, indexes in STOPPED_ZERO.items():
        if any(tables[name][i] != 0 for i in indexes):
            raise FormatError(f"Mechanism table {name} failed its stopped-entry check; wrong overlay base?")
    if tables["gear_speed"][0] <= 0 or tables["gear_speed"][1] <= tables["gear_speed"][0]:
        raise FormatError("Gear speed table is implausible")
    meta = {name: {"overlay_id": located[key][0], "overlay_offset": address - located[key][1], "decompilation_address": address,
                   "format": fmt, "values": tables[name], "evidence": evidence}
            for name, (key, address, fmt, evidence) in TABLES.items()}
    return tables, meta, {key: {"overlay_id": value[0], "decompilation_base": value[1]} for key, value in located.items()}


# ----- fixed-point helpers (game uses 20.12 fixed point and 16-bit angles) -----
def fx_mul(a, b):
    return (a * b) >> 12


def angle_radians(units):
    return units * TAU / 65536


def yaw_axis_z(yaw):
    """World axis of the actor's local +Z after a Y rotation (``Ry . Z``)."""
    return [math.sin(yaw), 0.0, math.cos(yaw)]


def yaw_axis_x(yaw):
    return [math.cos(yaw), 0.0, -math.sin(yaw)]


class _Counter:
    """DecIfAbove0 semantics: decrement while positive, return the resulting value."""

    def __init__(self, value):
        self.value = value

    def dec(self):
        if self.value > 0:
            self.value -= 1
        return self.value


def _approach(value, target, step):
    """ApproachLinear: move toward ``target`` by at most ``step``; True when it is reached."""
    if value < target:
        value = min(value + step, target)
    elif value > target:
        value = max(value - step, target)
    return value, value == target


def _simulate_cog(step, dwell, frames):
    angle, target, timer = 0, 0, _Counter(dwell)
    marks = []
    angles = [angle]
    for frame in range(frames):
        angle, arrived = _approach(angle, target, 0xC8)
        if arrived and timer.dec() == 0:
            target += step
            timer.value = dwell
            marks.append(frame + 1)
        angles.append(angle)
    if len(marks) < 4:
        raise FormatError("Cog tick simulation did not settle")
    cycle = marks[-1] - marks[-2]
    if any(b - a != cycle for a, b in zip(marks, marks[1:])):
        raise FormatError("Cog tick cycle is not periodic")
    return angles, marks, cycle


def simulate_cog_ticks(step, dwell, frames=6000):
    """CT_MECHA10 hand: steps by ``step`` units then dwells; returns (mean rate units/frame, cycle frames)."""
    _, _, cycle = _simulate_cog(step, dwell, frames)
    return step / cycle, cycle


def sampled_cog_rotation(step, dwell):
    angles, marks, cycle = _simulate_cog(step, dwell, 6000)
    start, end = marks[:2]
    return {
        "angles": [angle_radians(angle) for angle in angles[:end]],
        "cycle_start": start,
        "cycle_advance": angle_radians(step),
    }, cycle


def simulate_rotate_block(step, wait, frames=4000):
    """CT_MECHA01 block: wait, hop, rotate by ``step`` about local Z; returns cycle frames."""
    state, timer, offset, speed, angle, target = 0, _Counter(wait), 0, 0, 0, step
    marks = []
    for frame in range(frames):
        if state == 0:
            if timer.dec() == 0:
                state, speed = 1, -0x5000
        elif state == 1:
            speed += 0x800
            offset += speed
            if offset >= 0:
                offset, timer.value, state = 0, 6, 2
        elif state == 2:
            if timer.dec() == 0:
                angle, arrived = _approach(angle, target, 0x4B0)
                if arrived:
                    state, timer.value, target = 0, wait, target + step
                    marks.append(frame)
    if len(marks) < 4 or marks[-1] - marks[-2] != marks[-2] - marks[-3]:
        raise FormatError("Rotate-block simulation did not settle")
    return marks[-1] - marks[-2]


def simulate_pendulum(accel, start_angle=0x1964, frames=4000):
    """CT_MECHA03: constant-magnitude restoring acceleration; returns (amplitude units, period frames)."""
    angle, speed, direction = start_angle, 0, 1
    history = []
    for _ in range(frames):
        if angle * direction > 0:
            direction = -direction
        speed += accel * direction
        angle += speed
        history.append(angle)
    crossings = [i for i in range(1, len(history)) if history[i - 1] < 0 <= history[i]]
    if len(crossings) < 3:
        raise FormatError("Pendulum simulation did not oscillate")
    return max(abs(a) for a in history), (crossings[-1] - crossings[-2])


def simulate_bar(wait, frames=3000):
    """CT_MECHA05 piston: returns the travel (fixed-point) per frame over one cycle and its length."""
    state, travel, speed, timer = 0, 0, 0, _Counter(wait)
    series, cycles = [], []
    for _ in range(frames):
        previous = travel
        travel += speed
        reset = False
        if state == 0:
            if timer.dec() == 0:
                state, speed = 1, -0x8000
        elif state == 1:
            speed += 0xBAE
            if speed > 0:
                if timer.dec() != 0:
                    speed = 0
                else:
                    state, speed = 2, 0x1D000
        elif state == 2:
            crossed = travel == 0xFA000 or fx_mul(0xFA000 - travel, 0xFA000 - previous) < 0
            if crossed and -0x8000 < speed < 0x8000:
                state, speed, timer.value = 3, 0, 30
            else:
                m = 0x6666 if travel < 0xFA000 else -0x6666
                speed += m if fx_mul(speed, m) >= 0 else fx_mul(m, 0x2599)
        elif state == 3:
            if timer.dec() == 0:
                speed = -0x5000
                reset = travel < 0
        series.append(travel)
        if reset:
            cycles.append(len(series))
            state, travel, speed, timer = 0, 0, 0, _Counter(wait)
    if len(cycles) < 3 or cycles[-1] - cycles[-2] != cycles[-2] - cycles[-3]:
        raise FormatError("Bar simulation did not settle into a cycle")
    length = cycles[-1] - cycles[-2]
    return series[cycles[-3]:cycles[-3] + length], length


def _fit_sine(series, period):
    """Least-squares phase for center + amplitude * sin(2 pi t / period + phase); returns (center, amp, phase)."""
    low, high = min(series), max(series)
    center, amplitude = (high + low) / 2, (high - low) / 2
    best = None
    for step in range(720):
        phase = step * TAU / 720
        error = sum((center + amplitude * math.sin(TAU * i / period + phase) - value) ** 2
                    for i, value in enumerate(series))
        if best is None or error < best[0]:
            best = (error, phase)
    return center, amplitude, best[1]


def world_to_meters(value, scale):
    """Fixed-point world units (20.12) to framework meters: s16 world units / 1000 * scale."""
    return value / 4096 / 1000 * scale


SOURCE_ACTORS = {"CT_MECHA06": "gear", "CT_MECHA11": "platform", "CT_MECHA10": "hand", "CT_MECHA01": "cube",
                 "CT_MECHA03": "pendulum", "CT_MECHA05": "plunger", "CT_MECHA09": "elevator",
                 "CT_MECHA04L": "belt", "CT_MECHA04S": "belt"}
# The actors whose fixed-clock model was a reference approximation (a mean rate, a sine): the others, and the
# stopped clock, were exact already.
APPROXIMATED_ACTORS = {"CT_MECHA10", "CT_MECHA01", "CT_MECHA03", "CT_MECHA05"}
SOURCE_FILES = {
    "gear": "d_a_obj_ct_kaitendai.cpp", "platform": "d_a_obj_ct_mecha11.cpp", "hand": "d_a_obj_ct_mecha10.cpp",
    "cube": "d_a_obj_ct_rotate_block.cpp", "pendulum": "d_a_obj_ct_mecha03.cpp", "plunger": "d_a_obj_ct_mecha05.cpp",
    "elevator": "d_a_obj_ct_mecha09.cpp", "belt": "d_a_obj_ct_mecha04.cpp"}


def source_motion(name, setting, record, tables, scale):
    """The mechanism as its source state machine at 30 Hz (``ds_clock`` in the level).

    The table values of the clock setting are the ROM's; the random setting (2) reads the entries the source
    uses to start its random behaviors. Returns the same tuple as ``motion_for``.
    """
    clock = {value: key for key, value in CLOCK_SETTING.items()}[setting]
    yaw = angle_radians(record["rotation_raw"][1])
    actor = SOURCE_ACTORS[name]
    heading = [math.sin(yaw), 0.0, math.cos(yaw)]
    spec = {"actor": actor, "clock": clock, "unit_scale": scale / 1000}
    axis = [0, 1, 0]
    values = {}
    if actor == "gear":
        spec["speed"] = tables["gear_speed"][setting] if setting < 2 else 0
        values = {"yaw_units_per_frame": spec["speed"]}
    elif actor == "platform":
        spec["speed"] = tables["platform_spin_step"][setting]
        axis = yaw_axis_x(yaw)
        values = {"x_units_per_frame": spec["speed"]}
    elif actor == "hand":
        spec["step"], spec["wait"] = tables["cog_step"][0], tables["cog_dwell"][setting]
        values = {"step_units": spec["step"], "dwell_frames": spec["wait"]}
    elif actor == "cube":
        spec["step"], spec["wait"] = tables["block_step"][0], tables["block_wait"][setting]
        axis = yaw_axis_z(yaw)
        values = {"step_units": spec["step"], "wait_frames": spec["wait"]}
    elif actor == "pendulum":
        spec["speed"] = tables["pendulum_accel"][setting]
        axis = yaw_axis_z(yaw)
        values = {"accel_units": spec["speed"], "start_angle_units": 0x1964}
    elif actor == "plunger":
        spec["wait"], spec["travel"] = tables["bar_wait"][setting], 0xFA000
        axis = heading
        values = {"wait_frames": spec["wait"], "travel_fixed": 0xFA000}
    elif actor == "elevator":
        distance = record["param"] & 0xFF
        spec["speed"] = tables["elevator_speed"][setting]
        spec["travel"] = 0x1F4000 if distance in (0, 0xFF) else distance * 0xA000
        values = {"vertical_speed": spec["speed"], "travel_fixed": spec["travel"], "param_low_byte": distance}
    else:
        spec["speed"] = tables["belt_speed"][setting]
        axis = heading
        values = {"belt_speed": spec["speed"]}
    info = {"clock_setting": setting, "fidelity": "source_state_machine", "frames_per_second": FPS,
            "rom_values": values, "source": SOURCE_FILES[actor]}
    motion = {"kind": "rotate", "axis": axis, "speed": 0.0, "phase": 0.0, "ds_clock": spec}
    return [0.0, yaw, 0.0], motion, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], info


def motion_for(name, setting, record, tables, scale, *, sampled_hand=False, source_actors=False):
    """Return (rotation euler, motion dict or None, surface velocity, position offset, info) for a mechanism record.

    ``record`` has position (s16), rotation_raw and param. ``info`` carries ROM-exact parameters and the
    fidelity class ('exact' or 'reference_approximation'). The random setting, and every setting when
    ``source_actors`` is set (``all``, or ``approximated`` for the actors a mean rate stood in for), uses the source state machine of the actor instead.
    """
    if setting not in CLOCK_SETTING.values():
        raise FormatError(f"DS clock setting {setting} has no motion adapter")
    exact_fixed = source_actors is True or source_actors == "all" or (
        source_actors == "approximated" and setting != 3 and name in APPROXIMATED_ACTORS)
    if (exact_fixed or setting == 2) and name in SOURCE_ACTORS:
        return source_motion(name, setting, record, tables, scale)
    if setting == 2:
        raise FormatError(f"No random clock model for {name}")
    yaw = angle_radians(record["rotation_raw"][1])
    rotation = [0.0, yaw, 0.0]
    offset = [0.0, 0.0, 0.0]
    surface = [0.0, 0.0, 0.0]
    motion = None
    info = {"clock_setting": setting, "fidelity": "exact", "frames_per_second": FPS}
    if name == "CT_MECHA06":  # gear: yaw speed straight from the table
        speed = 0 if setting == 3 else tables["gear_speed"][setting]
        info["rom_values"] = {"yaw_units_per_frame": speed}
        if speed:
            motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": angle_radians(speed) * FPS, "phase": 0.0}
    elif name == "CT_MECHA11":
        step = tables["platform_spin_step"][setting]
        info["rom_values"] = {"x_units_per_frame": step}
        if step:
            motion = {"kind": "rotate", "axis": yaw_axis_x(yaw), "speed": angle_radians(step) * FPS, "phase": 0.0}
    elif name == "CT_MECHA10":
        dwell = tables["cog_dwell"][setting]
        step = tables["cog_step"][0]
        info["rom_values"] = {"step_units": step, "dwell_frames": dwell}
        if setting != 3 and sampled_hand:
            samples, cycle = sampled_cog_rotation(step, dwell)
            info.update(fidelity="source_frame_adapter", cycle_frames=cycle,
                        adapter="30 Hz angle samples with original startup dwell and cycle advance")
            motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0,
                      "sampled_rotation": samples}
        elif setting != 3:
            rate, cycle = simulate_cog_ticks(step, dwell)
            info.update(fidelity="reference_approximation", cycle_frames=cycle,
                        adapter="stepped rotation replaced by its mean rate; error is at most one step")
            motion = {"kind": "rotate", "axis": [0, 1, 0], "speed": angle_radians(rate) * FPS, "phase": 0.0}
    elif name == "CT_MECHA01":
        step, wait = tables["block_step"][0], tables["block_wait"][setting]
        info["rom_values"] = {"step_units": step, "wait_frames": wait}
        if setting != 3:
            cycle = simulate_rotate_block(step, wait)
            info.update(fidelity="reference_approximation", cycle_frames=cycle,
                        adapter="wait/hop/90-degree step replaced by its mean rotation rate; the hop is not modeled")
            motion = {"kind": "rotate", "axis": yaw_axis_z(yaw), "speed": angle_radians(step) * FPS / cycle, "phase": 0.0}
    elif name == "CT_MECHA03":
        accel = tables["pendulum_accel"][setting]
        info["rom_values"] = {"accel_units": accel, "start_angle_units": 0x1964}
        if setting == 3:
            rotation[2] = angle_radians(0x1964)
        else:
            amplitude, period = simulate_pendulum(accel)
            info.update(fidelity="reference_approximation", period_frames=period, amplitude_units=amplitude,
                        adapter="constant-acceleration oscillator replaced by a sine of equal amplitude/period")
            motion = {"kind": "swing", "axis": yaw_axis_z(yaw), "speed": TAU * FPS / period,
                      "amplitude": angle_radians(0x1964), "phase": math.pi / 2}
    elif name in ("CT_MECHA04L", "CT_MECHA04S"):
        belt = 0 if setting == 3 else tables["belt_speed"][setting]
        info["rom_values"] = {"belt_speed": belt}
        step = belt * 4 / 4096 * FPS  # world units / s along (sin yaw, cos yaw), as MoveActorOnBelt
        surface = [math.sin(yaw) * step * scale / 1000, 0.0, math.cos(yaw) * step * scale / 1000]
    elif name == "CT_MECHA09":
        distance = record["param"] & 0xFF
        height = 0x1F4000 if distance in (0, 0xFF) else distance * 0xA000
        speed = 0 if setting == 3 else tables["elevator_speed"][setting]
        info["rom_values"] = {"vertical_speed": speed, "travel_fixed": height, "param_low_byte": distance}
        if speed:
            top = world_to_meters(height, scale)
            motion = {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0.0, "amplitude": 0.0,
                      "path": [[0.0, 0.0, 0.0], [0.0, top, 0.0]], "path_speed": world_to_meters(speed, scale) * FPS,
                      "path_loop": False, "path_phase": 0.0, "path_offset": [0, 0, 0]}
    elif name == "CT_MECHA05":
        heading = [math.sin(yaw), 0.0, math.cos(yaw)]
        info["rom_values"] = {"wait_frames": tables["bar_wait"][setting], "travel_fixed": 0xFA000}
        if setting == 3:
            offset = [heading[0] * world_to_meters(0xFA000, scale), 0.0, heading[2] * world_to_meters(0xFA000, scale)]
        else:
            series, cycle = simulate_bar(tables["bar_wait"][setting])
            center, amplitude, phase = _fit_sine(series, cycle)
            info.update(fidelity="reference_approximation", cycle_frames=cycle, travel_min_fixed=min(series),
                        travel_max_fixed=max(series),
                        adapter="wind-up/strike/hold/retract replaced by a sine fitted to the simulated cycle")
            shift = world_to_meters(center, scale)
            offset = [heading[0] * shift, 0.0, heading[2] * shift]
            motion = {"kind": "ping_pong", "axis": heading, "speed": TAU * FPS / cycle,
                      "amplitude": world_to_meters(amplitude, scale), "phase": phase}
    else:
        raise FormatError(f"No mechanism model for {name}")
    return rotation, motion, surface, offset, info


def asset_ids_present(overlay_data, ids):
    return all(struct.pack("<I", i) in overlay_data for i in ids)
