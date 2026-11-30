"""Measure aligned running, braking and jump inputs at the static TTC entrance."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest
from compare_sm64_jumps import ROOT
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.reference import SM64Reference


MEASURED_GROUND_RESPONSE = {
    "start_speed": 2.4,
    "drive": 9.9,
    "drag": 0.7,
    "coast_deceleration": 9.0,
    "brake_deceleration": 36.0,
    "brake_threshold": 4.8,
    "turn_speed": 6.0,
}

MEASURED_LONG_JUMP_RESPONSE = {
    "drive": 13.5,
    "coast_deceleration": 3.15,
    "limit_deceleration": 9.0,
    "forward_threshold": 14.4,
    "reverse_threshold": 4.8,
    "lateral_speed": 3.0,
}

MEASURED_BACKFLIP_RESPONSE = {
    **MEASURED_LONG_JUMP_RESPONSE,
    "limit_deceleration": 18.0,
    "forward_threshold": 9.6,
}

# `update_air_without_turn` for the single, double, triple and side-flip actions: 32 units/frame
# forward threshold with 1 unit/frame of drag, 16 units/frame backwards with 2.
MEASURED_JUMP_RESPONSE = {
    **MEASURED_LONG_JUMP_RESPONSE,
    "forward_threshold": 9.6,
    "reverse_limit_deceleration": 18.0,
}

MEASURED_AIR_WALL_REBOUND = {
    "min_impact_speed": 2.4,
    "full_impact_speed": 8.0,
    "full_alignment": 0.995,
    "full_speed": 4.8,
    "glancing_speed": 2.4,
}


def schedules(direction):
    run_and_brake = np.zeros((26, 5), np.float32)
    run_and_brake[:16, :2] = direction
    running_jump = np.zeros((40, 5), np.float32)
    running_jump[:, :2] = direction
    running_jump[10:14, 2] = 1
    long_jump = np.zeros((41, 5), np.float32)
    long_jump[:, :2] = direction
    long_jump[10:13, 3] = 1
    long_jump[11:13, 2] = 1
    return {
        "run_and_brake": run_and_brake,
        "running_jump": running_jump,
        "running_crouch_jump": long_jump,
    }


def flat_pad():
    return {
        "schema_version": 1,
        "id": "fidelity_pad",
        "name": "Flat measurement pad",
        "physics_profile": "mario64",
        "spawn": {"position": [0, 0.55, 0], "yaw": 0},
        "bounds": {"min": [-180, -20, -180], "max": [180, 40, 180]},
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "variants": [{"id": "static"}],
        "default_variant": "static",
        "platforms": [{"id": "pad", "position": [0, -0.5, 0], "size": [220, 1, 220]}],
    }


def flat_schedules():
    for intensity, held in ((0.32, 47), (0.58, 61), (0.86, 73), (1.0, 80)):
        controls = np.zeros((held + 22, 5), np.float32)
        controls[:held, 1] = intensity
        yield f"straight_{intensity:.2f}", controls
    diagonal = np.zeros((76, 5), np.float32)
    diagonal[:54, :2] = [0.58, 0.58]
    yield "diagonal", diagonal
    for turn in ((0, 1), (-1, 0)):
        controls = np.zeros((86, 5), np.float32)
        controls[:32, 0] = 1
        controls[32:64, :2] = turn
        yield f"turn_to_{turn[0]}_{turn[1]}", controls
    backflip = np.zeros((75, 5), np.float32)
    backflip[:12, 3] = 1
    backflip[3:12, 2] = 1
    yield "standing_backflip", backflip
    yield from schedules([1, 0]).items()


def long_jump_schedules():
    for name, run_controls, run_stick, flight_stick, jump_hold in (
        ("short_run_forward", 8, 1.0, (1.0, 0.0), 2),
        ("forward", 10, 1.0, (1.0, 0.0), 2),
        ("fast_forward", 24, 1.0, (1.0, 0.0), 2),
        ("fast_takeoff", 40, 1.0, (1.0, 0.0), 2),
        ("partial_run", 32, 0.72, (1.0, 0.0), 2),
        ("neutral", 10, 1.0, (0.0, 0.0), 2),
        ("partial_forward", 10, 1.0, (0.58, 0.0), 2),
        ("reverse", 10, 1.0, (-1.0, 0.0), 2),
        ("side", 10, 1.0, (0.0, 0.8), 2),
        ("diagonal", 10, 1.0, (0.58, -0.58), 2),
        ("held_jump", 10, 1.0, (1.0, 0.0), 21),
        ("west_mixed", 16, 0.9, (0.43, 0.35), 1),
        ("high_speed_release", 60, 1.0, (0.0, 0.0), 1),
    ):
        takeoff = run_controls + 1
        controls = np.zeros((takeoff + 44, 5), np.float32)
        controls[: takeoff + 1, 0] = run_stick
        controls[run_controls : takeoff + 2, 3] = 1
        controls[takeoff : takeoff + jump_hold, 2] = 1
        controls[takeoff + 1 :, :2] = flight_stick
        if name == "west_mixed":
            controls[takeoff + 8 : takeoff + 17, :2] = [-0.7, 0.2]
            controls[takeoff + 17 :, :2] = 0
            controls[:, :2] *= -1
        yield f"long_jump_{name}", controls


def air_contact_schedules():
    for suffix, stick, hold in (
        ("tap", (0, 0), 1), ("held", (0, 0), 21), ("into_facing", (0, 0.7), 4),
        ("side", (0.6, 0), 4), ("backward", (0, -1), 4),
    ):
        controls = np.zeros((61, 5), np.float32)
        controls[3:6, 3] = 1
        controls[4:4 + hold, 2] = 1
        controls[5:, :2] = stick
        yield f"backflip_{suffix}", controls
    for suffix, stick in (
        ("head_on", (1, 0)), ("neutral_before_contact", (0, 0)), ("oblique", (0.85, 0.5)),
    ):
        controls = np.zeros((61, 5), np.float32)
        controls[:12, 0] = 1
        controls[10:13, 3] = 1
        controls[11:13, 2] = 1
        controls[12:, :2] = stick
        yield f"wall_{suffix}", controls


def jump_schedules():
    def inputs(run_controls, presses, total, *, run=(1.0, 0.0), flight=(1.0, 0.0)):
        controls = np.zeros((total, 5), np.float32)
        controls[:, :2] = flight
        controls[: run_controls + 1, :2] = run
        for first, held in presses:
            controls[first : first + held, 2] = 1
        return controls

    for held in (1, 4, 30):
        yield f"jump_standing_{held}", inputs(0, [(0, held)], 40, run=(0, 0), flight=(0, 0))
    for suffix, flight in (
        ("forward", (1.0, 0.0)), ("neutral", (0.0, 0.0)), ("reverse", (-1.0, 0.0)),
        ("side", (0.0, 0.8)), ("diagonal", (0.58, -0.58)),
    ):
        yield f"jump_running_{suffix}", inputs(16, [(16, 20)], 55, flight=flight)
    yield "jump_running_tap", inputs(16, [(16, 1)], 50)
    yield "jump_partial_stick", inputs(24, [(24, 6)], 62, run=(0.72, 0.0), flight=(0.43, 0.2))
    mixed = inputs(20, [(20, 9)], 60, flight=(0.6, 0.35))
    mixed[28:36, :2] = [-0.9, -0.2]
    mixed[36:, :2] = 0
    mixed[:, :2] *= -1
    yield "jump_west_mixed", mixed
    # The original needs one control of turnaround before A gives a side flip.
    yield "jump_side_flip", inputs(19, [(21, 4)], 70, flight=(-1.0, 0.0))
    yield "jump_reversal_same_control", inputs(20, [(21, 4)], 70, flight=(-1.0, 0.0))
    yield "jump_chain_to_triple", inputs(16, [(16, 12), (41, 12), (73, 12)], 120)
    yield "jump_chain_after_running", inputs(30, [(30, 20), (56, 3), (80, 20)], 125)


def turnaround_schedules():
    def inputs(run_controls, *, back=(-1.0, 0.0), run=1.0, release=0, press=None, total=40, jumps=()):
        controls = np.zeros((run_controls + total, 5), np.float32)
        controls[:run_controls, 0] = run
        controls[run_controls + release :, :2] = back
        for first, held in jumps:
            controls[first : first + held, 2] = 1
        if press is not None:
            controls[run_controls + press : run_controls + press + 3, 2] = 1
        # A neutral first control skips the heading check of `compare` for short approaches.
        return np.concatenate([np.zeros((1, 5), np.float32), controls])

    for run_controls in (4, 8, 12, 20, 30, 50):
        yield f"turn_back_after_{run_controls}", inputs(run_controls)
    for name, back in (
        ("135", (-0.7071, 0.7071)), ("-135", (-0.7071, -0.7071)), ("105", (-0.259, 0.966)),
        ("160", (-0.94, 0.342)), ("weak", (-0.4, 0.0)),
    ):
        yield f"turn_{name}", inputs(30, back=back)
    yield "turn_partial_run", inputs(30, run=0.72, back=(-0.86, 0.0))
    for release in (2, 4):
        yield f"turn_released_{release}", inputs(30, release=release)
    for press in (2, 8, 14):
        yield f"turn_side_flip_{press}", inputs(30, press=press, total=60)
    # A short running jump lands about twelve controls after the press at 17.
    for delay in (0, 4, 8):
        yield f"turn_after_landing_{delay}", inputs(29 + delay, jumps=((17, 2),))
    yield "turn_after_landing_side_flip", inputs(29, press=8, total=60, jumps=((17, 2),))
    # Added after the port was written, to check inputs it had not been compared on.
    for run_controls in (6, 10, 16, 40):
        yield f"other_back_after_{run_controls}", inputs(run_controls)
    for name, back in (("120", (-0.5, 0.866)), ("-110", (-0.342, -0.94)), ("150", (-0.866, 0.5))):
        yield f"other_{name}", inputs(24, back=back)
    yield "other_partial_run", inputs(24, run=0.86, back=(-0.65, -0.2))
    for release in (3, 7):
        yield f"other_released_{release}", inputs(24, release=release)
    for press in (5, 11, 19):
        yield f"other_side_flip_{press}", inputs(24, press=press, total=60)
    for delay in (2, 6):
        yield f"other_after_landing_{delay}", inputs(33 + delay, jumps=((21, 6),))
    # The stick changes again while the turnaround is under way.
    for name, first, later in (
        ("forward_again_in_skid", 3, (1.0, 0.0)), ("sideways_in_skid", 3, (0.0, 1.0)),
        ("turns_further_in_skid", 3, (-0.7071, -0.7071)), ("neutral_in_finish", 9, (0.0, 0.0)),
        ("sideways_in_finish", 9, (-0.5, 0.866)), ("reverses_in_finish", 10, (1.0, 0.0)),
    ):
        controls = inputs(24)
        controls[1 + 24 + first :, :2] = later
        yield f"other_{name}", controls


def landing_schedules():
    """Inputs around the touchdown of calibrated jumps. Every row starts with a neutral
    control. The short running jump lands on control 31, the standing jump on 18."""
    def running(after=(1.0, 0.0), release=31, *, total=75, presses=(), changes=()):
        controls = np.zeros((total, 5), np.float32)
        controls[1:release, 0] = 1
        controls[release:, :2] = after
        controls[17:19, 2] = 1
        for first, stick in changes:
            controls[first:, :2] = stick
        for first in presses:
            controls[first : first + 2, 2] = 1
        return controls

    # The stick is released before touchdown and pushed again during or after the stop.
    for offset in (3, 4, 5, 10, 17, 18, 22):
        yield f"landing_released_side_at_{offset}", running((0, 0), 26, changes=((31 + offset, (0, 1.0)),))
    yield "landing_released_back_at_6", running((0, 0), 26, changes=((37, (-1.0, 0)),))
    yield "landing_released_forward_at_8", running((0, 0), 26, changes=((39, (1.0, 0)),))
    yield "landing_released_on_the_ground", running((1.0, 0), changes=((33, (0, 0)),))
    # A during the landing or its stop starts the next jump.
    for offset in (1, 3):
        yield f"landing_side_jump_at_{offset}", running((0, 0.8), 24, presses=(31 + offset,))
        yield f"landing_released_jump_at_{offset}", running((0, 0), 26, presses=(31 + offset,))
    yield "landing_released_jump_at_9", running((0, 0), 26, presses=(40,))
    yield "landing_forward_jump_at_2", running((1.0, 0), presses=(33,))
    # Flight inputs that leave sideways or backward speed at touchdown.
    for name, stick in (
        ("side_left", (0.0, -1.0)), ("back_diagonal", (-0.7, 0.7)), ("back_partial", (-0.5, 0.0)),
        ("diagonal_partial", (0.4, -0.5)),
    ):
        yield f"landing_{name}", running(stick, 22)
    for name, after, back in (
        ("back_then_forward", (-1.0, 0.0), (1.0, 0.0)), ("side_then_forward", (0.0, 1.0), (1.0, 0.0)),
        ("side_then_release", (0.0, 1.0), (0.0, 0.0)),
    ):
        yield f"landing_{name}", running(after, 22, changes=((36, back),))
    # A standing jump drifted with the stick in the air.
    for name, air, ground in (
        ("drift_then_release", (0.0, 1.0), (0.0, 0.0)), ("drift_held", (0.0, 1.0), (0.0, 1.0)),
        ("drift_back_held", (-1.0, 0.0), (-1.0, 0.0)),
    ):
        controls = np.zeros((70, 5), np.float32)
        controls[6:18, :2] = air
        controls[18:, :2] = ground
        controls[2:6, 2] = 1
        yield f"landing_standing_{name}", controls
    # Backflips, whose flight leaves backward speed.
    for name, ground in (("neutral", (0.0, 0.0)), ("forward", (1.0, 0.0)), ("back", (-1.0, 0.0)), ("side", (0.0, 1.0))):
        controls = np.zeros((85, 5), np.float32)
        controls[4:7, 3] = 1
        controls[5:6, 2] = 1
        controls[30:, :2] = ground
        yield f"landing_backflip_{name}", controls
    # Side flips out of a turnaround.
    for name, ground in (("held", (-1.0, 0.0)), ("released", (0.0, 0.0)), ("sideways", (0.0, 1.0))):
        controls = np.zeros((100, 5), np.float32)
        controls[1:31, 0] = 1
        controls[31:60, 0] = -1
        controls[34:37, 2] = 1
        controls[60:, :2] = ground
        yield f"landing_side_flip_{name}", controls


def long_landing_schedules():
    """Inputs around the touchdown of a long jump. Every row starts with a neutral
    control; the stick-forward long jump lands on control 42."""
    land = 42

    def jump(after=(1.0, 0.0), release=13, *, total=100, changes=(), presses=(), crouches=()):
        controls = np.zeros((total, 5), np.float32)
        controls[1:release, 0] = 1
        controls[release:, :2] = after
        controls[11:14, 3] = 1
        controls[12:14, 2] = 1
        for first, stick in changes:
            controls[first:, :2] = stick
        for first in presses:
            controls[first : first + 2, 2] = 1
        for first, held in crouches:
            controls[first : first + held, 3] = 1
        return controls

    # The stick is released before touchdown and pushed again during or after the stop.
    for offset in (3, 5, 6, 7, 12, 19, 20, 25, 29, 30, 34):
        yield f"long_landing_released_side_at_{offset}", jump(
            release=land - 4, after=(0, 0), changes=((land + offset, (0, 1.0)),))
    yield "long_landing_released_back_at_9", jump(release=land - 4, after=(0, 0), changes=((land + 9, (-1.0, 0)),))
    yield "long_landing_released_on_the_ground", jump(changes=((land + 2, (0, 0)),))
    # A without Z is ignored by the landing; with Z it long jumps again.
    for offset in (1, 3, 5, 6, 8):
        yield f"long_landing_jump_at_{offset}", jump(presses=(land + offset,))
    for offset in (2, 4):
        yield f"long_landing_crouch_jump_at_{offset}", jump(
            presses=(land + offset,), crouches=((land + offset - 1, 3),))
    yield "long_landing_released_jump_at_9", jump(release=land - 4, after=(0, 0), presses=(land + 9,))
    # Flight inputs that leave sideways or slow speed, then ground changes.
    for name, air in (("side", (0.0, -1.0)), ("back", (-1.0, 0.0)), ("diagonal", (0.5, 0.6))):
        yield f"long_landing_{name}", jump(air, 16)
    yield "long_landing_side_then_forward_at_3", jump((0.0, 1.0), 16, changes=((land + 3, (1.0, 0)),))
    yield "long_landing_side_then_release_at_2", jump((0.0, 1.0), 16, changes=((land + 2, (0, 0)),))
    yield "long_landing_turns_back_at_8", jump(changes=((land + 8, (-1.0, 0)),))
    yield "long_landing_turns_back_at_2", jump(changes=((land + 2, (-1.0, 0)),))


def walking_schedules():
    """Flat-ground running, stick changes, releases and restarts. Every row starts with a
    neutral control."""
    def inputs(total, *changes, jumps=()):
        controls = np.zeros((total, 5), np.float32)
        for first, stick in changes:
            controls[first:, :2] = stick
        for first in jumps:
            controls[first : first + 3, 2] = 1
        return controls

    for magnitude in (1.0, 0.86, 0.72, 0.58, 0.43, 0.3):
        yield f"walk_steady_{magnitude:.2f}", inputs(75, (1, (magnitude, 0)))
    yield "walk_slows_to_half", inputs(80, (1, (1.0, 0)), (31, (0.5, 0)))
    yield "walk_speeds_up", inputs(80, (1, (0.5, 0)), (31, (1.0, 0)))
    for name, stick in (("45", (0.7071, 0.7071)), ("90", (0.0, 1.0))):
        yield f"walk_turn_{name}", inputs(70, (1, (1.0, 0)), (31, stick))
    circle = inputs(80, (1, (1.0, 0)))
    angles = np.radians(np.arange(60) * 4.0)
    circle[20:, 0], circle[20:, 1] = np.cos(angles), np.sin(angles)
    yield "walk_circle", circle
    # Releases from a run (braking) and from a slow start (decelerating), then a push.
    for wait in (2, 6, 7, 9, 12, 16, 20, 24, 28):
        yield f"walk_braked_then_side_{wait}", inputs(90, (1, (1.0, 0)), (31, (0, 0)), (31 + wait, (0, 1.0)))
    yield "walk_braked_then_back_14", inputs(90, (1, (1.0, 0)), (31, (0, 0)), (45, (-1.0, 0)))
    yield "walk_slow_release_then_side_3", inputs(70, (1, (1.0, 0)), (7, (0, 0)), (10, (0, 1.0)))
    yield "walk_slow_release_then_side_12", inputs(70, (1, (1.0, 0)), (7, (0, 0)), (19, (0, 1.0)))
    yield "walk_braked_then_jump_12", inputs(70, (1, (1.0, 0)), (31, (0, 0)), jumps=(43,))
    yield "walk_running_jump", inputs(90, (1, (1.0, 0)), jumps=(45,))


def walking_held_out_schedules():
    """Written after the walk matched the first matrix and its two defects were fixed:
    other stick strengths, turns, release timings and restarts, and pushes into a wall."""
    def inputs(total, *changes, jumps=()):
        controls = np.zeros((total, 5), np.float32)
        for first, stick in changes:
            controls[first:, :2] = stick
        for first in jumps:
            controls[first : first + 3, 2] = 1
        return controls

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    for magnitude in (0.93, 0.65, 0.5, 0.36, 0.2):
        yield f"held_steady_{magnitude:.2f}", inputs(70, (1, angled(25, magnitude)))
    for degrees in (60, 99, 101, -75):
        yield f"held_turn_{degrees}", inputs(75, (1, (1.0, 0)), (28, angled(degrees)))
    yield "held_turn_135_slow", inputs(70, (1, (1.0, 0)), (6, angled(135)))
    zigzag = inputs(90, (1, (1.0, 0)))
    for index, first in enumerate(range(20, 90, 7)):
        zigzag[first:, :2] = angled(35 if index % 2 == 0 else -35)
    yield "held_zigzag", zigzag
    for run, wait, back in ((3, 1, 180), (5, 4, 135), (9, 1, 0), (9, 10, -90), (15, 1, 90), (15, 4, 180),
                            (21, 18, 60), (21, 19, -135), (40, 1, 0), (40, 3, 180), (40, 30, -120)):
        yield (f"held_release_after_{run}_push_{back}_at_{wait}",
               inputs(run + wait + 40, (1, (1.0, 0)), (1 + run, (0, 0)), (1 + run + wait, angled(back))))
    yield "held_partial_release_push", inputs(80, (1, angled(0, 0.72)), (30, (0, 0)), (36, angled(70, 0.5)))
    yield "held_slow_push_after_stop", inputs(80, (1, (1.0, 0)), (25, (0, 0)), (36, angled(40, 0.35)))
    yield "held_double_release", inputs(
        90, (1, (1.0, 0)), (20, (0, 0)), (23, angled(150)), (27, (0, 0)), (31, angled(-60)), (50, (0, 0)))
    for name, release, jump in (("walking", None, 40), ("braking", 30, 32), ("slowing", 5, 8), ("stopped", 30, 44)):
        changes = [(1, angled(0, 0.86))] + ([] if release is None else [(release, (0, 0))])
        yield f"held_jump_while_{name}", inputs(75, *changes, jumps=(jump,))
    yield "held_jump_release_push", inputs(100, (1, (1.0, 0)), (24, (0, 0)), (48, angled(110)), jumps=(20,))
    # A wall 6.5 m ahead: walk into it, then steer or back away.
    yield "wall_walk_into", inputs(60, (1, (1.0, 0)))
    yield "wall_walk_along", inputs(80, (1, (1.0, 0)), (40, (0, 1.0)))
    yield "wall_walk_away", inputs(80, (1, (1.0, 0)), (40, (-1.0, 0)))


def crouch_schedules():
    """Crouch slides from a run: when A comes, the stick during the slide and releasing Z.
    Every row starts with a neutral control."""
    def slide(run=24, *, press=None, z_held=40, during=(1.0, 0.0), stick=(1.0, 0.0), total=75, release=None):
        controls = np.zeros((total, 5), np.float32)
        controls[1 : run + 1, :2] = stick
        controls[run + 1 :, :2] = during
        controls[run + 1 : run + 1 + z_held, 3] = 1
        if release is not None:
            controls[release:, :2] = 0
        if press is not None:
            controls[run + 1 + press : run + 3 + press, 2] = 1
        return controls

    for press in (0, 1, 2, 4, 8, 20):
        yield f"crouch_jump_after_{press}", slide(press=press)
    yield "crouch_slide_to_stop", slide()
    yield "crouch_slide_neutral", slide(during=(0.0, 0.0))
    yield "crouch_slide_sideways", slide(during=(0.0, 1.0))
    yield "crouch_slide_diagonal", slide(during=(0.7071, -0.7071))
    yield "crouch_slide_back", slide(during=(-1.0, 0.0))
    yield "crouch_released_then_jump_3", slide(press=3, z_held=1)
    yield "crouch_slow_jump", slide(4, press=6)


def crouch_held_out_schedules():
    """Written after the crouch slide matched the first crouch matrix: other run-ups,
    press timings, slide directions, a second Z and Z outside a run. The slides end
    with a jump or a release before Mario would start to crawl."""
    def inputs(run, *, stick=(1.0, 0.0), z=(0, 6), during=None, press=None, total=None, extra=(), changes=()):
        total = total or run + 55
        controls = np.zeros((total, 5), np.float32)
        controls[1 : run + 1, :2] = stick
        controls[run + 1 :, :2] = stick if during is None else during
        controls[run + 1 + z[0] : run + 1 + z[0] + z[1], 3] = 1
        for first, held in extra:
            controls[run + 1 + first : run + 1 + first + held, 3] = 1
        for first, new in changes:
            controls[run + 1 + first :, :2] = new
        if press is not None:
            controls[run + 1 + press : run + 3 + press, 2] = 1
        return controls

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    for run, press in ((7, 3), (11, 6), (15, 12), (40, 3), (40, 16), (60, 9), (13, 16)):
        yield f"held_crouch_run_{run}_jump_{press}", inputs(run, z=(0, press + 2), press=press)
    for degrees in (45, -60, 99, -30):
        yield f"held_crouch_slide_{degrees}_jump_10", inputs(30, during=angled(degrees), z=(0, 12), press=10)
    yield "held_crouch_partial_run_jump_5", inputs(30, stick=angled(0, 0.72), z=(0, 7), press=5)
    yield "held_crouch_weak_slide_jump_8", inputs(30, during=angled(70, 0.4), z=(0, 10), press=8)
    yield "held_crouch_neutral_after_2_jump_9", inputs(30, z=(0, 11), changes=((2, (0, 0)),), press=9)
    yield "held_crouch_tap_z_jump_14", inputs(30, z=(0, 1), press=14)
    yield "held_crouch_second_z_jump_9", inputs(30, z=(0, 2), extra=((7, 4),), press=9)
    # Z while braking or decelerating, and while a turnaround is under way.
    yield "held_crouch_z_while_braking", inputs(30, z=(2, 3), changes=((0, (0, 0)),), total=75)
    yield "held_crouch_z_while_decelerating", inputs(6, z=(2, 8), changes=((0, (0, 0)),), press=6)
    yield "held_crouch_z_in_turnaround", inputs(30, during=(-1.0, 0.0), z=(3, 30), total=70)
    yield "held_crouch_turn_back_after_slide", inputs(30, z=(0, 2), changes=((4, (-1.0, 0.0)),), total=70)
    # Long jumps with other flight inputs after longer slides.
    for name, flight in (("side", (0.0, 1.0)), ("back", (-1.0, 0.0)), ("neutral", (0.0, 0.0))):
        yield f"held_crouch_long_jump_{name}", inputs(34, z=(0, 6), press=4, changes=((6, flight),), total=100)


def crawl_schedules():
    """Crouching from a stop, crawling, and standing up again. Every row starts with a
    neutral control."""
    def timeline(total, *spans):
        controls = np.zeros((total, 5), np.float32)
        for first, held, column, value in spans:
            if column == 0:
                controls[first : first + held, :2] = value
            else:
                controls[first : first + held, column] = value
        return controls

    stick, jump, crouch = 0, 2, 3
    ahead, side, back = (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)
    yield "crawl_crouch_and_stand", timeline(40, (1, 20, crouch, 1))
    yield "crawl_crouch_tap", timeline(30, (1, 1, crouch, 1))
    yield "crawl_forward_release_stick", timeline(80, (1, 70, crouch, 1), (12, 40, stick, ahead))
    yield "crawl_forward_release_crouch", timeline(80, (1, 50, crouch, 1), (12, 60, stick, ahead))
    yield "crawl_stick_with_crouch", timeline(60, (1, 40, crouch, 1), (1, 40, stick, ahead))
    yield "crawl_turns", timeline(110, (1, 100, crouch, 1), (12, 30, stick, ahead), (42, 30, stick, side),
                                  (72, 30, stick, back))
    yield "crawl_partial", timeline(60, (1, 50, crouch, 1), (12, 36, stick, (0.5, 0.0)))
    for press in (2, 6, 20):
        yield f"crawl_stand_jump_at_{press}", timeline(60, (1, 40, crouch, 1), (press, 2, jump, 1))
    yield "crawl_moving_jump", timeline(70, (1, 40, crouch, 1), (12, 40, stick, ahead), (30, 2, jump, 1))
    yield "crawl_walk_after_standing", timeline(70, (1, 20, crouch, 1), (24, 40, stick, ahead))


def crawl_held_out_schedules():
    """Written after crouching and crawling matched the first crawl matrix: buttons during
    the animations, jumps out of every action, slides that end crouched and other sticks.
    No row presses A on the control that first presses Z."""
    def timeline(total, stick=(), crouch=(), jump=()):
        controls = np.zeros((total, 5), np.float32)
        for first, held, value in stick:
            controls[first : first + held, :2] = value
        for first, held in crouch:
            controls[first : first + held, 3] = 1
        for first in jump:
            controls[first : first + 2, 2] = 1
        return controls

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    ahead = (1.0, 0.0)
    # Inside the standing crouch and the crawl.
    for press in (3, 5, 7):
        yield f"held_crawl_stand_jump_at_{press}", timeline(60, crouch=[(1, 40)], jump=[press])
    for press in (13, 16, 19):
        yield f"held_crawl_starting_jump_at_{press}", timeline(
            70, stick=[(12, 30, ahead)], crouch=[(1, 45)], jump=[press])
    for press in (22, 26, 30):
        yield f"held_crawl_standing_up_jump_at_{press}", timeline(70, crouch=[(1, 20)], jump=[press])
    for press in (31, 34, 37):
        yield f"held_crawl_stopping_jump_at_{press}", timeline(
            75, stick=[(12, 18, ahead)], crouch=[(1, 60)], jump=[press])
    yield "held_crawl_released_during_start", timeline(60, stick=[(12, 20, ahead)], crouch=[(1, 14)])
    yield "held_crawl_stick_released_during_start", timeline(60, stick=[(12, 3, ahead)], crouch=[(1, 45)])
    yield "held_crawl_stick_during_start_crouch", timeline(60, stick=[(3, 2, ahead)], crouch=[(1, 45)])
    yield "held_crawl_z_again_while_standing_up", timeline(60, crouch=[(1, 10), (14, 30)])
    yield "held_crawl_stick_back_while_stopping", timeline(
        80, stick=[(12, 20, ahead), (35, 20, angled(90))], crouch=[(1, 70)])
    yield "held_crawl_walks_off_standing", timeline(
        80, stick=[(12, 15, ahead), (40, 25, angled(-45))], crouch=[(1, 28)])
    yield "held_crawl_weak", timeline(70, stick=[(12, 45, angled(25, 0.3))], crouch=[(1, 60)])
    yield "held_crawl_reversal", timeline(
        90, stick=[(12, 25, ahead), (37, 40, angled(180))], crouch=[(1, 80)])
    yield "held_crawl_strength_changes", timeline(
        90, stick=[(12, 20, ahead), (32, 20, angled(135, 0.6)), (52, 25, angled(-150, 0.85))],
        crouch=[(1, 80)])
    yield "held_crawl_z_gap", timeline(80, stick=[(12, 50, ahead)], crouch=[(1, 25), (30, 40)])
    yield "held_crawl_z_with_stick_jump", timeline(
        60, stick=[(1, 40, angled(60))], crouch=[(1, 40)], jump=[20])
    # Slides that end crouched, standing up or crawling.
    run = [(1, 8, ahead)]
    for press in (14, 18, 22):
        yield f"held_crawl_slide_released_jump_at_{press}", timeline(
            75, stick=[(1, 8, ahead)], crouch=[(9, 3)], jump=[press + 8])
    yield "held_crawl_slide_to_crouch", timeline(
        90, stick=run, crouch=[(9, 55)])
    yield "held_crawl_slide_to_backflip", timeline(
        100, stick=run, crouch=[(9, 60)], jump=[55])
    yield "held_crawl_slide_to_side_crawl", timeline(
        90, stick=[(1, 8, ahead), (30, 40, angled(90))], crouch=[(9, 70)])
    yield "held_crawl_slide_stick_held", timeline(
        110, stick=[(1, 90, ahead)], crouch=[(9, 85)])
    yield "held_crawl_z_held_through_braking", timeline(
        100, stick=[(1, 30, ahead)], crouch=[(33, 55)])
    yield "held_crawl_z_held_then_walk", timeline(
        90, stick=[(1, 30, ahead), (70, 18, ahead)], crouch=[(33, 25)])


def ledge_pad(height, edge):
    """The flat pad with a raised start that ends `edge` metres ahead of the spawn."""
    document = flat_pad()
    document["spawn"]["position"] = [0, height + 0.55, 0]
    document["platforms"].append(
        {"id": "ledge", "position": [(edge - 10) / 2, height / 2, 0], "size": [edge + 10, height, 40]}
    )
    return document


def timeline(total, stick=(), crouch=(), jump=()):
    """`stick` rows are (first control, controls, direction), `crouch` rows (first control,
    controls); each A press lasts two controls."""
    controls = np.zeros((total, 5), np.float32)
    for first, held, value in stick:
        controls[first : first + held, :2] = value
    for first, held in crouch:
        controls[first : first + held, 3] = 1
    for first in jump:
        controls[first : first + 2, 2] = 1
    return controls


def fall_schedules():
    """Walking off a ledge without jumping. Each row gives the ledge's height and the
    distance to its edge; a full stick leaves a 3 m edge on control 19."""
    ahead, side, back = (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)
    run = [(1, 59, ahead)]
    # Steps the source stays on, and falls.
    for height in (0.3, 0.7, 0.99, 1.2, 2.0, 3.0, 5.0, 10.0):
        yield f"fall_run_off_{height}", (height, 3.0), timeline(60, stick=run)
    yield "fall_slow_walk_off", (3.0, 1.0), timeline(70, stick=[(1, 69, (0.4, 0.0))])
    # The stick in the air.
    for name, flight in (("neutral", (0.0, 0.0)), ("side", side), ("back", back)):
        yield f"fall_air_stick_{name}", (4.0, 3.0), timeline(60, stick=[(1, 21, ahead), (22, 38, flight)])
    yield "fall_released_keeps_released", (3.0, 3.0), timeline(70, stick=[(1, 24, ahead)])
    # A in the air does nothing; on the landing it jumps again, as after a single jump.
    for press in (19, 20, 22, 26):
        yield f"fall_jump_in_air_at_{press}", (3.0, 3.0), timeline(70, stick=[(1, 69, ahead)], jump=[press])
    for press in (33, 35, 38, 42):
        yield f"fall_jump_after_landing_at_{press}", (3.0, 3.0), timeline(
            90, stick=[(1, 89, ahead)], jump=[press])
    # Other ground actions that leave the ledge.
    yield "fall_while_braking", (3.0, 2.95), timeline(60, stick=[(1, 16, ahead)])
    yield "fall_while_decelerating", (3.0, 0.5), timeline(60, stick=[(1, 6, ahead)])
    yield "fall_while_turning_around", (3.0, 2.75), timeline(70, stick=[(1, 16, ahead), (17, 53, back)])
    yield "fall_while_crouch_sliding", (3.0, 3.0), timeline(70, stick=[(1, 30, ahead)], crouch=[(15, 40)])
    yield "fall_while_crawling", (3.0, 0.4), timeline(90, stick=[(12, 60, ahead)], crouch=[(1, 80)])
    yield "fall_diagonal", (3.0, 2.0), timeline(60, stick=[(1, 59, (0.7, 0.7))])
    # A landing whose run leaves the next edge.
    yield "fall_from_a_jump_landing", (3.0, 5.2), timeline(70, stick=[(1, 69, ahead)], jump=[8])


def fall_held_out_schedules():
    """Written after the falls of the first matrix matched: other heights, edges, sticks and
    actions. No row walks slowly off a drop above 1.6 m, where the source climbs down to
    hang from the ledge, and no row presses Z in the air."""
    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    ahead = (1.0, 0.0)
    for height, edge, magnitude in ((1.3, 2.2, 0.9), (2.4, 3.7, 0.8), (4.4, 1.6, 1.0),
                                    (7.7, 4.3, 0.75), (10.5, 2.6, 1.0)):
        yield f"held_fall_{height}_{edge}_{magnitude}", (height, edge), timeline(
            80, stick=[(1, 79, (magnitude, 0.0))])
    # Walking slowly off a drop too low for the climb down.
    for height, magnitude in ((1.2, 0.35), (1.5, 0.5)):
        yield f"held_fall_slow_{height}", (height, 0.9), timeline(80, stick=[(1, 79, (magnitude, 0.0))])
    for degrees in (30, 60, -48):
        yield f"held_fall_angle_{degrees}", (2.7, 1.4), timeline(75, stick=[(1, 74, angled(degrees))])
    # The stick in the air.
    yield "held_fall_air_release_then_push", (6.0, 2.4), timeline(
        90, stick=[(1, 18, ahead), (27, 50, ahead)])
    yield "held_fall_air_diagonal", (5.0, 2.0), timeline(
        80, stick=[(1, 17, ahead), (18, 40, angled(45))])
    yield "held_fall_air_weak", (5.0, 2.0), timeline(
        80, stick=[(1, 17, ahead), (18, 60, angled(-100, 0.4))])
    circle = timeline(80, stick=[(1, 18, ahead)])
    sweep = np.radians(np.arange(40) * 11.0)
    circle[19:59, 0], circle[19:59, 1] = np.cos(sweep), np.sin(sweep)
    yield "held_fall_air_circle", (8.0, 2.8), circle
    # A around the control that leaves the ledge and around the landing.
    for press in (14, 17, 18, 21):
        yield f"held_fall_edge_jump_at_{press}", (2.2, 2.45), timeline(
            75, stick=[(1, 74, ahead)], jump=[press])
    yield "held_fall_two_jumps_after_landing", (2.0, 2.0), timeline(
        130, stick=[(1, 129, ahead)], jump=[31, 58])
    yield "held_fall_three_jumps_after_landing", (1.5, 1.8), timeline(
        170, stick=[(1, 169, ahead)], jump=[27, 55, 92])
    yield "held_fall_released_landing_jump", (3.4, 2.3), timeline(
        80, stick=[(1, 20, ahead)], jump=[35])
    # Landing with the stick released or turned.
    yield "held_fall_lands_released_then_walks", (2.5, 2.5), timeline(
        90, stick=[(1, 24, ahead), (55, 30, angled(90))])
    yield "held_fall_lands_turned", (2.5, 2.5), timeline(
        80, stick=[(1, 26, ahead), (27, 50, angled(120))])
    # Other ground actions that leave the ledge.
    yield "held_fall_braking_low", (1.4, 2.0), timeline(70, stick=[(1, 13, ahead)])
    yield "held_fall_decelerating_then_push", (2.0, 0.65), timeline(
        70, stick=[(1, 6, ahead), (12, 50, ahead)])
    yield "held_fall_sharp_turn", (3.2, 2.7), timeline(
        70, stick=[(1, 15, ahead), (16, 54, angled(80))])
    yield "held_fall_slide_late_edge", (2.2, 4.0), timeline(
        90, stick=[(1, 40, ahead)], crouch=[(17, 60)])
    yield "held_fall_slide_steered", (3.0, 3.2), timeline(
        80, stick=[(1, 16, ahead), (17, 40, angled(40))], crouch=[(16, 50)])
    yield "held_fall_slide_released", (1.8, 2.7), timeline(
        90, stick=[(1, 15, ahead)], crouch=[(16, 50)])
    yield "held_fall_crawl_angled", (1.1, 0.5), timeline(
        100, stick=[(12, 80, angled(35))], crouch=[(1, 95)])
    yield "held_fall_after_long_jump", (2.8, 6.4), timeline(
        90, stick=[(1, 89, ahead)], crouch=[(11, 3)], jump=[12])
    yield "held_fall_after_a_landing_released", (2.6, 4.9), timeline(
        90, stick=[(1, 28, ahead)], jump=[8])
    yield "held_fall_low_step_walking", (0.55, 2.1), timeline(60, stick=[(1, 59, (0.7, 0.0))])
    yield "held_fall_low_step_diagonal", (0.2, 1.5), timeline(60, stick=[(1, 59, angled(50))])


def walled_pad(walls):
    """The flat pad with upright walls, each (distance to its face along x, height of its
    bottom); a negative distance puts the wall behind the start."""
    document = flat_pad()
    for index, (face, bottom) in enumerate(walls):
        document["platforms"].append({
            "id": f"wall_{index}",
            "position": [face + float(np.copysign(0.25, face)), (bottom + 12) / 2, 0],
            "size": [0.5, 12 - bottom, 60],
        })
    return document


def wall_schedules():
    """Running, jumping and braking into tall walls, and kicking off them. With the face
    5 m ahead, a full-stick jump pressed on control 14 reaches it on control 26."""
    ahead, back = (1.0, 0.0), (-1.0, 0.0)

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    def case(walls, total=80, stick=((1, 79, ahead),), crouch=(), jump=()):
        return [(face, bottom) for face, bottom in walls], timeline(total, stick=stick, crouch=crouch, jump=jump)

    one = lambda face: [(face, 0.0)]
    for face in (3.0, 3.6, 4.4, 5.0, 5.6):
        yield f"wall_jump_into_{face}", *case(one(face), jump=[14])
    # A around the hit: the control after it is the first that kicks.
    for press in (24, 26, 27, 28, 29, 30, 31, 32):
        yield f"wall_kick_at_{press}", *case(one(5.0), jump=[14, press])
    yield "wall_kick_then_release", *case(one(5.0), stick=[(1, 27, ahead)], jump=[14, 27])
    yield "wall_kick_then_back", *case(one(5.0), stick=[(1, 27, ahead), (28, 50, back)], jump=[14, 27])
    yield "wall_bonk_then_back", *case(one(5.0), stick=[(1, 26, ahead), (27, 50, back)], jump=[14])
    yield "wall_bonk_stick_released", *case(one(5.0), stick=[(1, 24, ahead)], jump=[14])
    yield "wall_kick_between_two", *case([(5.0, 0.0), (-1.2, 2.2)], total=90,
                                         stick=[(1, 89, ahead)], jump=[14, 27, 48])
    # Angles: within 45 degrees of head on the flight bounces; further off it slides.
    for degrees in (20, 38, 52, 65):
        yield f"wall_angled_{degrees}", *case(one(3.6), stick=[(1, 79, angled(degrees))], jump=[10])
    yield "wall_angled_30_kick", *case(one(3.6), stick=[(1, 79, angled(30))], jump=[10, 25])
    # Hitting slowly only stops the flight.
    yield "wall_slow_jump", *case(one(1.4), stick=[(1, 79, (0.55, 0.0))], jump=[6])
    yield "wall_standing_jump_forward", *case(one(1.1), stick=[(12, 60, ahead)], jump=[11])
    # A backflip hits a wall behind with its back, and a long jump hits hard.
    yield "wall_behind_backflip", *case(one(-1.5), stick=(), crouch=[(3, 8)], jump=[8])
    yield "wall_long_jump", *case(one(6.5), crouch=[(11, 3)], jump=[12])
    yield "wall_long_jump_kick", *case(one(6.5), crouch=[(11, 3)], jump=[12, 27])
    # On the ground.
    yield "wall_walk_into", *case(one(2.5))
    yield "wall_walk_angled_30", *case(one(2.0), stick=[(1, 79, angled(30))])
    yield "wall_walk_angled_70", *case(one(1.0), stick=[(1, 79, angled(70))])
    yield "wall_walk_then_away", *case(one(2.5), stick=[(1, 35, ahead), (36, 40, back)])
    yield "wall_walk_into_and_jump", *case(one(2.5), jump=[40])
    yield "wall_slow_brake_into", *case(one(1.15), stick=[(1, 9, ahead)])
    yield "wall_decelerate_into", *case(one(0.95), stick=[(1, 6, ahead)])
    # Braking or sliding fast into a wall knocks Mario back.
    yield "wall_fast_brake_into", *case(one(3.0), stick=[(1, 16, ahead)], total=90)
    yield "wall_slide_into", *case(one(3.6), stick=[(1, 79, ahead)], crouch=[(15, 60)], total=90)
    yield "wall_fast_slide_into", *case(one(2.8), stick=[(1, 79, ahead)], crouch=[(15, 60)], total=90)


def wall_held_out_schedules():
    """Written after the wall matrix matched: other distances, jumps, angles, kick timings
    and ground actions. No row reaches the top of a wall."""
    ahead, back = (1.0, 0.0), (-1.0, 0.0)

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    def case(walls, total=90, stick=None, crouch=(), jump=()):
        stick = ((1, total - 1, ahead),) if stick is None else stick
        return list(walls), timeline(total, stick=stick, crouch=crouch, jump=jump)

    one = lambda face: [(face, 0.0)]
    for face, press in ((2.4, 9), (4.0, 12), (4.8, 15), (6.2, 18), (7.4, 22)):
        yield f"held_wall_jump_{face}_{press}", *case(one(face), jump=[press])
    for magnitude in (0.8, 0.6):
        yield f"held_wall_partial_{magnitude}", *case(one(3.2), stick=[(1, 89, (magnitude, 0.0))],
                                                      jump=[14])
    for degrees in (-12, -30, 42, -50, 58):
        yield f"held_wall_angle_{degrees}", *case(one(3.4), stick=[(1, 89, angled(degrees))],
                                                  jump=[11])
    for degrees, press in ((-25, 26), (15, 29)):
        yield f"held_wall_angle_kick_{degrees}", *case(
            one(3.4), stick=[(1, 89, angled(degrees))], jump=[11, press])
    # Double and triple jumps, and a side flip.
    yield "held_wall_double_jump", *case(one(9.0), stick=[(1, 89, ahead)], jump=[10, 28])
    yield "held_wall_double_jump_kick", *case(one(8.0), total=100, stick=[(1, 99, ahead)],
                                              jump=[10, 28, 42])
    yield "held_wall_triple_jump", *case(one(14.5), total=120, stick=[(1, 119, ahead)],
                                         jump=[12, 31, 52])
    # The wall stands clear of the source's radius at the start.
    yield "held_wall_side_flip", *case([(-0.8, 0.0)], stick=[(1, 20, ahead), (21, 40, back)],
                                       jump=[23])
    yield "held_wall_side_flip_kick", *case(
        [(-0.8, 0.0)], stick=[(1, 20, ahead), (21, 69, back)], jump=[23, 37])
    # Kicks after kicks between two walls, and other timings after a long jump.
    yield "held_wall_three_kicks", *case(
        [(3.4, 0.0), (-0.6, 2.2)], total=110, jump=[10, 21, 39, 56])
    for press in (28, 30, 31, 32):
        yield f"held_wall_long_jump_kick_{press}", *case(one(6.5), crouch=[(11, 3)],
                                                         jump=[12, press])
    for face in (5.2, 8.0):
        yield f"held_wall_long_jump_{face}", *case(one(face), crouch=[(11, 3)], jump=[12])
    yield "held_wall_long_jump_angled", *case(
        one(5.8), stick=[(1, 89, angled(24))], crouch=[(11, 3)], jump=[12])
    yield "held_wall_long_jump_then_walk_back", *case(
        one(6.5), total=100, stick=[(1, 40, ahead), (41, 59, back)], crouch=[(11, 3)], jump=[12])
    yield "held_wall_long_jump_jump_while_down", *case(
        one(6.5), crouch=[(11, 3)], jump=[12, 45, 75])
    # A backflip into a wall behind, with A in the air.
    yield "held_wall_backflip_press", *case([(-1.0, 0.0)], stick=(), crouch=[(3, 8)],
                                            jump=[8, 20])
    # Bouncing back, then A on the ground, and turning during the landing.
    for press in (34, 40):
        yield f"held_wall_bonk_then_jump_{press}", *case(one(5.0), jump=[14, press])
    yield "held_wall_bonk_then_side", *case(one(5.0), stick=[(1, 26, ahead), (27, 63, angled(90))],
                                            jump=[14])
    yield "held_wall_kick_then_crouch", *case(one(5.0), stick=[(1, 40, ahead)],
                                              crouch=[(38, 30)], jump=[14, 27])
    # On the ground.
    for degrees in (-20, 48, -72, 86):
        yield f"held_wall_walk_angle_{degrees}", *case(one(1.3), stick=[(1, 89, angled(degrees))])
    yield "held_wall_walk_weak", *case(one(1.2), stick=[(1, 89, (0.45, 0.0))])
    yield "held_wall_walk_back_behind", *case([(-1.8, 0.0)], stick=[(1, 89, back)])
    yield "held_wall_push_then_release", *case(one(1.6), stick=[(1, 30, ahead)])
    yield "held_wall_push_then_along", *case(one(1.6), stick=[(1, 30, ahead), (31, 59, angled(90))])
    yield "held_wall_brake_angled", *case(one(2.9), stick=[(1, 16, angled(22))])
    yield "held_wall_fast_brake_later", *case(one(4.4), stick=[(1, 22, ahead)])
    yield "held_wall_knock_then_push", *case(one(3.0), total=100,
                                             stick=[(1, 16, ahead), (17, 83, ahead)])
    yield "held_wall_slide_angled", *case(one(2.7), stick=[(1, 14, ahead), (15, 40, angled(20))],
                                          crouch=[(15, 60)])
    yield "held_wall_slide_released", *case(one(2.75), total=110, stick=[(1, 14, ahead)],
                                            crouch=[(15, 3)])
    yield "held_wall_knock_jump_pressed", *case(one(2.8), total=100, stick=[(1, 99, ahead)],
                                                crouch=[(15, 30)], jump=[30, 70])
    yield "held_wall_crawl_into", *case(one(1.1), stick=[(12, 70, ahead)], crouch=[(1, 85)])


def pound_schedules():
    """The ground pound out of every flight that reads crouch, on the same control as A,
    ignored where the source ignores it, and what follows the impact. Each row gives its
    geometry: None for the flat pad, ("walls", [...]) or ("ledge", (height, edge))."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)

    def case(geometry=None, total=90, stick=(), crouch=(), jump=()):
        return geometry, timeline(total, stick=stick, crouch=crouch, jump=jump)

    for press in (11, 14, 20, 24):
        yield f"pound_jump_at_{press}", *case(crouch=[(press, 2)], jump=[8])
    run = [(1, 89, ahead)]
    yield "pound_running_jump", *case(stick=run, crouch=[(18, 2)], jump=[12])
    yield "pound_double_jump", *case(stick=run, crouch=[(40, 2)], jump=[10, 29])
    yield "pound_backflip", *case(crouch=[(3, 8), (16, 2)], jump=[8])
    yield "pound_side_flip", *case(stick=[(1, 20, ahead), (21, 69, back)], crouch=[(30, 2)],
                                   jump=[23])
    yield "pound_wall_kick", *case(("walls", [(5.0, 0.0)]), stick=run, crouch=[(34, 2)],
                                   jump=[14, 27])
    yield "pound_fall", *case(("ledge", (4.0, 3.0)), stick=[(1, 22, ahead)], crouch=[(24, 2)])
    # A and crouch on one control.
    yield "pound_with_a_standing", *case(crouch=[(8, 2)], jump=[8])
    yield "pound_with_a_running", *case(stick=run, crouch=[(12, 2)], jump=[12])
    yield "pound_with_a_braking", *case(stick=[(1, 14, ahead)], crouch=[(15, 2)], jump=[15])
    yield "pound_with_a_wall_kick", *case(("walls", [(5.0, 0.0)]), stick=run, crouch=[(27, 2)],
                                          jump=[14, 27])
    # A long jump and a bounce off a wall do not read crouch.
    yield "pound_ignored_long_jump", *case(stick=run, crouch=[(11, 3), (20, 2)], jump=[12])
    yield "pound_ignored_bounce", *case(("walls", [(5.0, 0.0)]), stick=run, crouch=[(28, 2)],
                                        jump=[14])
    yield "pound_held_crouch", *case(crouch=[(14, 40)], jump=[8])
    # After the impact.
    pound = dict(crouch=[(14, 2)])
    for press in (35, 38, 41, 52, 60, 62):
        yield f"pound_then_jump_{press}", *case(crouch=[(14, 2)], jump=[8, press], total=100)
    for first in (35, 40, 45, 55, 59, 60, 61, 64):
        yield f"pound_then_walk_{first}", *case(crouch=[(14, 2)], jump=[8], total=100,
                                                stick=[(first, 99 - first, ahead)])
    for first in (45, 62):
        yield f"pound_then_crouch_{first}", *case(crouch=[(14, 2), (first, 30)], jump=[8],
                                                  total=100)
    yield "pound_running_then_keep_stick", *case(stick=run, crouch=[(18, 2)], jump=[12],
                                                 total=90)


def pound_held_out_schedules():
    """Written after the ground pound matrix matched: other timings, flights, drops, walls
    nearby, A with crouch from other actions and other inputs around the impact."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    def case(geometry=None, total=100, stick=(), crouch=(), jump=()):
        return geometry, timeline(total, stick=stick, crouch=crouch, jump=jump)

    run = [(1, 99, ahead)]
    for press in (9, 10, 17, 22, 23):
        yield f"held_pound_jump_at_{press}", *case(crouch=[(press, 2)], jump=[8])
    for press in (15, 22, 27):
        yield f"held_pound_running_at_{press}", *case(stick=run, crouch=[(press, 2)], jump=[12])
    yield "held_pound_angled", *case(stick=[(1, 99, angled(38))], crouch=[(19, 2)], jump=[11])
    yield "held_pound_stick_back_in_air", *case(stick=[(1, 14, ahead), (15, 60, back)],
                                                crouch=[(20, 2)], jump=[12])
    yield "held_pound_triple_jump", *case(total=130, stick=[(1, 129, ahead)], crouch=[(64, 2)],
                                          jump=[12, 31, 52])
    # Falls from other heights, and onto the floor below a ledge's edge.
    for height, press in ((1.5, 23), (6.0, 30), (9.0, 38)):
        yield f"held_pound_fall_{height}", *case(("ledge", (height, 3.0)),
                                                 stick=[(1, press - 2, ahead)],
                                                 crouch=[(press, 2)])
    yield "held_pound_fall_near_edge", *case(("ledge", (2.5, 3.0)), stick=[(1, 19, ahead)],
                                             crouch=[(20, 2)])
    yield "held_pound_fall_then_walk", *case(("ledge", (3.0, 2.6)), stick=run, crouch=[(24, 2)])
    yield "held_pound_jump_off_ledge", *case(("ledge", (2.0, 4.0)), stick=run, crouch=[(26, 2)],
                                             jump=[14])
    # A wall nearby, and a wall kick that reads crouch late.
    yield "held_pound_before_wall", *case(("walls", [(5.1, 0.0)]), stick=run, crouch=[(25, 2)],
                                          jump=[14])
    yield "held_pound_after_kick_late", *case(("walls", [(5.0, 0.0)]), stick=run,
                                              crouch=[(36, 2)], jump=[14, 29])
    yield "held_pound_walk_into_wall_after", *case(("walls", [(3.4, 0.0)]), total=110,
                                                   stick=[(1, 109, ahead)], crouch=[(16, 2)],
                                                   jump=[11])
    # A and crouch on one control from other actions.
    yield "held_pound_with_a_walking_slow", *case(stick=[(1, 99, (0.4, 0.0))], crouch=[(14, 2)],
                                                  jump=[14])
    yield "held_pound_with_a_turning", *case(stick=[(1, 18, ahead), (19, 80, back)],
                                             crouch=[(21, 2)], jump=[21])
    yield "held_pound_with_a_after_landing", *case(stick=run, crouch=[(31, 2)], jump=[12, 31])
    yield "held_pound_with_a_after_pound", *case(crouch=[(14, 2), (44, 2)], jump=[8, 44])
    yield "held_pound_with_a_crouched", *case(crouch=[(3, 10), (20, 2)], jump=[20])
    yield "held_pound_twice", *case(total=130, crouch=[(14, 2), (74, 2)], jump=[8, 66])
    yield "held_pound_a_in_air", *case(crouch=[(14, 2)], jump=[8, 20, 30])
    yield "held_pound_stick_in_air", *case(crouch=[(14, 2)], jump=[8], stick=[(16, 20, side)])
    # Inputs around the impact.
    for first, direction in ((36, side), (42, back), (50, angled(120)), (59, side),
                             (62, back), (41, angled(-60, 0.4))):
        yield f"held_pound_walk_{first}_{round(direction[0], 2)}_{round(direction[1], 2)}", *case(
            crouch=[(14, 2)], jump=[8], stick=[(first, 99 - first, direction)])
    yield "held_pound_stick_tap_while_standing", *case(
        crouch=[(14, 2)], jump=[8], stick=[(45, 2, side), (70, 20, ahead)])
    for press in (34, 40, 59, 61):
        yield f"held_pound_a_at_{press}", *case(crouch=[(14, 2)], jump=[8, press])
    yield "held_pound_a_with_stick_standing", *case(crouch=[(14, 2)], jump=[8, 48],
                                                    stick=[(46, 40, side)])
    yield "held_pound_crouch_held_through", *case(crouch=[(14, 60)], jump=[8])
    yield "held_pound_crouch_then_jump", *case(crouch=[(14, 2), (66, 20)], jump=[8, 75])


def box_pad(height, face):
    """The flat pad with a raised block whose near face stands `face` metres ahead; a
    negative distance puts it behind the start."""
    document = flat_pad()
    document["platforms"].append({
        "id": "block", "position": [face + float(np.copysign(7.0, face)), height / 2, 0],
        "size": [14, height, 40],
    })
    return document


def tower_pad(height, edge):
    """A raised start high enough to hurt, with bounds that reach above it."""
    document = ledge_pad(height, edge)
    document["bounds"]["max"][1] = 80
    return document


def mesh_edge_pad(height, degrees, distance):
    """A raised floor made of triangles, as imported courses are: its edge passes
    `distance` metres from the start, turned `degrees` from facing the walk, with a
    vertical side hanging from it."""
    angle = np.radians(degrees)
    normal = np.array([np.cos(angle), 0.0, np.sin(angle)])
    corners = [[(distance - z * normal[2]) / normal[0], height, z] for z in (-8.0, 8.0)]
    far = [[-14.0, height, -8.0], [-14.0, height, 8.0]]
    vertices = [*far, *corners, *[[x, 0.0, z] for x, _, z in corners]]

    def facing(triangle, out):
        a, b, c = (np.array(vertices[i]) for i in triangle)
        return triangle if np.cross(b - a, c - a) @ out > 0 else [triangle[0], triangle[2], triangle[1]]

    document = flat_pad()
    document["spawn"]["position"] = [0, height + 0.55, 0]
    document["meshes"] = [{
        "id": "edge",
        "vertices": [[round(float(v), 4) for v in vertex] for vertex in vertices],
        "triangles": [facing(t, (0, 1, 0)) for t in ([0, 2, 3], [0, 3, 1])]
        + [facing(t, normal) for t in ([2, 4, 5], [2, 5, 3])],
    }]
    return document


def geometry_pad(geometry):
    """The pad a row of the geometry matrices runs on, or None for the flat pad."""
    if geometry is None:
        return None
    kind, value = geometry
    if kind == "walls":
        return walled_pad(value)
    return {"ledge": ledge_pad, "box": box_pad, "tower": tower_pad,
            "mesh_edge": mesh_edge_pad}[kind](*value)


def ledge_grab_schedules():
    """Climbing down from slow walks, catching ledges in jumps and what follows a grab."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)

    def case(geometry, total=120, stick=(), crouch=(), jump=()):
        return geometry, timeline(total, stick=stick, crouch=crouch, jump=jump)

    drop = ("ledge", (3.0, 1.0))
    slow = (1, 24, (0.4, 0.0))
    yield "ledge_climb_down", *case(drop, stick=[slow])
    yield "ledge_climb_down_a", *case(drop, stick=[slow], jump=[60])
    yield "ledge_climb_down_a_early", *case(drop, stick=[slow], jump=[30])
    yield "ledge_climb_down_toward", *case(drop, stick=[slow, (60, 59, back)])
    yield "ledge_climb_down_toward_tap", *case(drop, stick=[slow, (60, 2, back)])
    yield "ledge_climb_down_toward_held_early", *case(drop, stick=[slow, (28, 91, back)])
    yield "ledge_climb_down_away", *case(drop, stick=[slow, (60, 20, ahead)])
    yield "ledge_climb_down_z", *case(drop, stick=[slow], crouch=[(60, 2)])
    yield "ledge_climb_down_then_walk", *case(drop, total=140, stick=[slow, (110, 29, side)],
                                              jump=[60])
    yield "ledge_low_drop_falls", *case(("ledge", (1.5, 1.0)), total=60, stick=[(1, 59, (0.4, 0.0))])
    # Jumps into blocks of several heights.
    for height, face, press in ((1.8, 3.6, 10), (2.2, 3.6, 10), (2.6, 3.6, 10), (3.0, 3.6, 10),
                                (2.2, 5.0, 14), (1.5, 2.6, 9)):
        yield f"ledge_jump_{height}_{face}", *case(("box", (height, face)), total=70,
                                                   stick=[(1, 69, ahead)], jump=[press])
    grab = ("box", (2.6, 3.6))
    run = (1, 17, ahead)
    yield "ledge_grab_then_wait", *case(grab, stick=[run], jump=[10])
    yield "ledge_grab_then_a", *case(grab, stick=[run], jump=[10, 50])
    yield "ledge_grab_then_toward", *case(grab, stick=[run, (50, 60, ahead)], jump=[10])
    yield "ledge_grab_then_away", *case(grab, stick=[run, (50, 20, back)], jump=[10])
    yield "ledge_grab_then_z", *case(grab, stick=[run], jump=[10], crouch=[(50, 2)])
    yield "ledge_grab_stick_held", *case(grab, stick=[(1, 100, ahead)], jump=[10])
    # Other flights.
    yield "ledge_double_jump", *case(("box", (3.4, 7.0)), total=90, stick=[(1, 89, ahead)],
                                     jump=[10, 28])
    yield "ledge_triple_jump_never_grabs", *case(("box", (4.2, 11.5)), total=110,
                                                 stick=[(1, 109, ahead)], jump=[12, 31, 52])
    yield "ledge_long_jump", *case(("box", (1.6, 6.0)), total=70, stick=[(1, 69, ahead)],
                                   crouch=[(11, 3)], jump=[12])
    yield "ledge_standing_jump", *case(("box", (1.7, 0.8)), total=70, stick=[(12, 57, ahead)],
                                       jump=[11])
    yield "ledge_backflip_never_grabs", *case(("box", (2.4, -0.9)), total=70, crouch=[(3, 8)],
                                              jump=[8])


def ledge_grab_held_out_schedules():
    """Written after the ledge matrix matched: other walks off, inputs while hanging and
    climbing, other blocks, angles and flights."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)

    def angled(degrees, magnitude=1.0):
        return (magnitude * np.cos(np.radians(degrees)), magnitude * np.sin(np.radians(degrees)))

    def case(geometry, total=130, stick=(), crouch=(), jump=()):
        return geometry, timeline(total, stick=stick, crouch=crouch, jump=jump)

    # Walking off at other speeds and angles.
    for height, magnitude in ((2.2, 0.3), (4.5, 0.45), (2.0, 0.55), (3.0, 0.65), (3.0, 0.52)):
        yield f"held_ledge_walk_off_{height}_{magnitude}", *case(
            ("ledge", (height, 1.2)), stick=[(1, 29, (magnitude, 0.0))])
    for degrees in (30, -45, 65):
        yield f"held_ledge_walk_off_angle_{degrees}", *case(
            ("ledge", (3.0, 0.8)), stick=[(1, 29, angled(degrees, 0.45))])
    yield "held_ledge_walk_off_after_run", *case(
        ("ledge", (3.0, 2.2)), stick=[(1, 8, ahead), (9, 40, (0.4, 0.0))])
    # While hanging.
    drop = ("ledge", (3.0, 1.0))
    slow = (1, 24, (0.4, 0.0))
    for name, direction in (("80", angled(100)), ("100", angled(80)), ("weak", (-0.15, 0.0))):
        yield f"held_ledge_stick_{name}", *case(drop, stick=[slow, (55, 60, direction)])
    yield "held_ledge_away_before_stick_reads", *case(drop, stick=[slow, (29, 4, ahead)])
    yield "held_ledge_away_then_hold_early", *case(drop, stick=[slow, (29, 30, ahead)])
    yield "held_ledge_a_with_stick_away", *case(drop, stick=[slow, (55, 30, ahead)], jump=[55])
    yield "held_ledge_z_with_a", *case(drop, stick=[slow], jump=[55], crouch=[(55, 2)])
    yield "held_ledge_crouch_held_from_walk", *case(drop, stick=[slow], crouch=[(20, 80)])
    # While climbing.
    for press in (60, 75, 78, 90):
        yield f"held_ledge_slow_climb_a_at_{press}", *case(
            drop, stick=[slow, (45, 2, back)], jump=[press])
    for first in (60, 72, 74, 82):
        yield f"held_ledge_slow_climb_stick_at_{first}", *case(
            drop, stick=[slow, (45, 2, back), (first, 40, side)])
    yield "held_ledge_fast_climb_stick_held", *case(
        drop, stick=[slow, (52, 77, side)], jump=[50])
    yield "held_ledge_fast_climb_a_again", *case(drop, stick=[slow], jump=[50, 56, 75])
    yield "held_ledge_climb_then_walk_off_again", *case(
        drop, total=160, stick=[slow, (90, 69, (0.4, 0.0))], jump=[50])
    # Blocks of other heights and distances, and angles.
    for height, face, press in ((1.4, 2.4, 8), (1.9, 3.0, 9), (2.4, 4.2, 11), (2.8, 3.4, 10),
                                (2.0, 5.6, 14), (2.5, 2.2, 8)):
        yield f"held_ledge_block_{height}_{face}", *case(
            ("box", (height, face)), total=70, stick=[(1, 69, ahead)], jump=[press])
    for degrees in (-22, 35, 52):
        yield f"held_ledge_block_angle_{degrees}", *case(
            ("box", (2.1, 3.0)), total=80, stick=[(1, 79, angled(degrees))], jump=[11])
    yield "held_ledge_block_released", *case(("box", (2.0, 3.4)), total=70,
                                            stick=[(1, 15, ahead)], jump=[10])
    yield "held_ledge_block_partial", *case(("box", (2.0, 3.0)), total=80,
                                           stick=[(1, 79, (0.7, 0.0))], jump=[12])
    yield "held_ledge_block_early_jump", *case(("box", (1.2, 1.2)), total=60,
                                              stick=[(1, 59, ahead)], jump=[3])
    yield "held_ledge_block_double", *case(("box", (3.0, 6.0)), total=90,
                                          stick=[(1, 89, ahead)], jump=[9, 27])
    yield "held_ledge_block_side_flip", *case(("box", (2.4, -1.2)), total=80,
                                             stick=[(1, 20, ahead), (21, 59, back)], jump=[23])
    yield "held_ledge_block_wall_kick", *case(
        ("walls", [(3.4, 0.0)]), total=90, stick=[(1, 89, ahead)], jump=[11, 22])
    yield "held_ledge_block_long_jump", *case(("box", (2.2, 7.0)), total=80,
                                             stick=[(1, 79, ahead)], crouch=[(13, 3)], jump=[14])
    yield "held_ledge_block_pound_never_grabs", *case(
        ("box", (1.6, 3.2)), total=70, stick=[(1, 69, ahead)], jump=[10], crouch=[(15, 2)])
    yield "held_ledge_fall_onto_block_edge", *case(
        ("ledge", (3.0, 1.4)), total=60, stick=[(1, 59, ahead)])


def fall_damage_schedules():
    """Falls from heights that hurt, and what the original does after them. Each row runs
    off a tower; the stick drops as it leaves unless the row holds it."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)

    def case(height, total=200, stick=(), crouch=(), jump=(), edge=1.5):
        return ("tower", (height, edge)), timeline(total, stick=stick, crouch=crouch, jump=jump)

    run = (1, 14, ahead)
    for height in (10.0, 11.0, 11.4, 11.7, 14.0, 20.0, 29.0, 31.0, 34.0):
        yield f"fall_from_{height}", *case(height, stick=[run])
    yield "fall_squished_walks", *case(14.0, stick=[run, (55, 100, ahead)])
    yield "fall_squished_turns", *case(14.0, stick=[run, (50, 60, side), (110, 60, back)])
    yield "fall_squished_jumps_twice", *case(14.0, stick=[(1, 150, ahead)], jump=[62, 82, 104])
    yield "fall_squished_air_control", *case(14.0, stick=[run, (70, 50, ahead)], jump=[64])
    yield "fall_hard_ignores_input", *case(32.0, stick=[run, (60, 120, ahead)], jump=[70, 100],
                                           crouch=[(80, 20)])
    yield "fall_hard_then_walks", *case(32.0, total=220, stick=[run, (170, 49, side)])
    yield "fall_pound_resets_the_height", *case(14.0, stick=[run], crouch=[(35, 2)])
    yield "fall_held_stick", *case(12.5, stick=[(1, 150, ahead)])
    # A landing's own actions do not read the crouch button.
    for press in (38, 41, 47, 53, 60):
        yield f"fall_stop_crouch_jump_at_{press}", *case(
            10.0, stick=[run], crouch=[(37, 40)], jump=[press])
    for press in (27, 31, 38):
        yield f"fall_jump_stop_crouch_jump_at_{press}", None, timeline(
            80, crouch=[(24, 30)], jump=[3, press])
    for press in (39, 44, 52):
        yield f"fall_long_stop_crouch_jump_at_{press}", None, timeline(
            90, stick=[(1, 14, ahead)], crouch=[(10, 4), (33, 30)], jump=[12, press])
    for press in (34, 38, 46):
        yield f"fall_backflip_stop_crouch_jump_at_{press}", None, timeline(
            90, crouch=[(3, 8), (28, 30)], jump=[6, press])


def fall_damage_held_out_schedules():
    """Further falls that hurt, written before running them."""
    ahead, back, side = (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)
    half, slant = (0.5, 0.0), (0.7, 0.7)

    def case(height, total=210, stick=(), crouch=(), jump=(), edge=1.5):
        return ("tower", (height, edge)), timeline(total, stick=stick, crouch=crouch, jump=jump)

    run = (1, 14, ahead)
    for height in (11.45, 11.55, 11.62, 12.8, 17.0, 29.9, 30.1):
        yield f"fall_near_{height}", *case(height, stick=[(1, 16, slant)])
    yield "fall_running_stick_held_31", *case(31.5, stick=[(1, 200, ahead)])
    yield "fall_running_stick_held_18", *case(18.0, stick=[(1, 200, slant)])
    yield "fall_slow_walk_off", *case(13.0, stick=[(1, 60, half)], edge=0.6)
    yield "fall_jump_off_low_tower", *case(10.0, stick=[(1, 40, ahead)], jump=[8], edge=2.0)
    yield "fall_jump_off_edge_29", *case(28.4, stick=[(1, 40, ahead)], jump=[8], edge=2.0)
    yield "fall_standing_jump_beside", *case(10.5, stick=[(14, 60, ahead)], jump=[12], edge=0.4)
    yield "fall_long_jump_off", *case(12.4, stick=[(1, 40, ahead)], crouch=[(9, 6)], jump=[11], edge=2.5)
    yield "fall_long_jump_off_31", *case(31.0, stick=[(1, 40, ahead)], crouch=[(9, 6)], jump=[11], edge=2.5)
    yield "fall_pound_early_14", *case(14.0, stick=[run, (90, 60, ahead)], crouch=[(20, 2)])
    yield "fall_pound_early_34", *case(34.0, stick=[run, (150, 50, ahead)], crouch=[(20, 2)])
    yield "fall_pound_midway_34", *case(34.0, stick=[run, (150, 50, side)], crouch=[(50, 2)])
    yield "fall_pound_late_20", *case(20.0, stick=[run], crouch=[(48, 2)], jump=[90, 120])
    yield "fall_pound_then_squished_jump", *case(14.0, stick=[run], crouch=[(22, 2)], jump=[64, 80, 96])
    yield "fall_climb_down_12", *case(12.2, stick=[(1, 30, (0.35, 0.0))], crouch=[(60, 2)], edge=0.5)
    yield "fall_climb_down_14", *case(14.0, stick=[(1, 30, (0.35, 0.0))], crouch=[(60, 2)], edge=0.5)
    yield "fall_squished_side_flip", *case(
        14.0, stick=[run, (52, 14, ahead), (66, 60, back)], jump=[68])
    yield "fall_squished_long_jump", *case(
        14.0, stick=[run, (50, 80, ahead)], crouch=[(60, 8)], jump=[62])
    yield "fall_squished_backflip", *case(14.0, stick=[run], crouch=[(48, 20)], jump=[56])
    yield "fall_squished_crawls", *case(
        14.0, stick=[run, (54, 40, side)], crouch=[(48, 60)])
    yield "fall_squished_half_stick", *case(14.0, stick=[run, (48, 100, half)])
    yield "fall_squished_skids", *case(14.0, stick=[run, (48, 14, ahead), (62, 50, back)])
    for press in (68, 70, 71, 72, 74):
        yield f"fall_squish_ends_jump_at_{press}", *case(
            14.0, stick=[run, (50, 80, ahead)], jump=[press])
    yield "fall_squish_ends_double", *case(14.0, stick=[(1, 160, ahead)], jump=[66, 90, 118])
    yield "fall_hard_jump_after", *case(
        32.0, total=240, stick=[run, (160, 60, ahead)], jump=[150, 175, 196])
    yield "fall_hard_crouch_after", *case(
        32.0, total=240, stick=[run, (175, 40, ahead)], crouch=[(146, 25)], jump=[156])
    yield "fall_hard_pushes_early", *case(32.0, total=230, stick=[run, (120, 100, back)])


def mesh_edge_schedules():
    """Walking off and along the edge of a floor made of triangles."""
    ahead, along = (1.0, 0.0), (0.0, 1.0)

    def row(geometry, stick, strength=1.0, total=60):
        value = (stick[0] * strength, stick[1] * strength)
        return ("mesh_edge", geometry), timeline(total, stick=[(1, 40, value)])

    for degrees in (0, 45, -45, 70):
        for distance in (1.5, 1.53):
            yield f"edge_{degrees}_at_{distance}", *row((3.0, degrees, distance), ahead)
        yield f"edge_{degrees}_half_stick", *row((3.0, degrees, 0.8), ahead, 0.7)
    for distance in (0.4, 0.2, 0.05, 0.01):
        yield f"edge_along_{distance}", *row((3.0, 0, distance), along)


def mesh_edge_held_out_schedules():
    """Further walks at triangle edges, written before running them."""
    ahead, along = (1.0, 0.0), (0.0, 1.0)

    def row(geometry, stick=(), crouch=(), jump=(), total=70):
        return ("mesh_edge", geometry), timeline(total, stick=stick, crouch=crouch, jump=jump)

    for degrees, distance in ((20, 1.2), (-30, 2.07), (55, 1.77), (-65, 1.31), (80, 0.62)):
        yield f"edge_further_{degrees}", *row((3.0, degrees, distance), stick=[(1, 40, ahead)])
    yield "edge_step_height", *row((0.6, 45, 1.4), stick=[(1, 40, ahead)])
    yield "edge_shallow_drop", *row((0.3, -20, 1.1), stick=[(1, 40, ahead)])
    yield "edge_deep", *row((9.0, 35, 1.9), stick=[(1, 30, ahead)])
    for degrees in (0, 12, -12):
        yield f"edge_along_turned_{degrees}", *row(
            (3.0, degrees, 0.3), stick=[(1, 14, along)])
    yield "edge_along_then_off", *row(
        (3.0, 0, 0.25), stick=[(1, 14, along), (15, 20, ahead)])
    yield "edge_weave", *row(
        (3.0, 0, 0.35), stick=[(1, 8, along), (9, 6, (0.4, 0.9)), (15, 8, along), (23, 20, (0.7, 0.7))])
    yield "edge_jump_beside", *row((3.0, 0, 0.2), stick=[(1, 30, along)], jump=[10])
    yield "edge_stand_and_jump", *row((3.0, 0, 0.08), jump=[10])
    yield "edge_brake_before", *row(
        (3.0, 25, 1.6), stick=[(1, 9, ahead), (10, 20, (-1.0, 0.0))])
    yield "edge_crouch_slide_off", *row((3.0, 30, 1.9), stick=[(1, 40, ahead)], crouch=[(9, 20)])
    yield "edge_crawl_along", *row((3.0, 8, 0.4), stick=[(12, 40, along)], crouch=[(3, 50)])
    yield "edge_slow_climb_down", *row((3.0, 40, 0.5), stick=[(1, 20, (0.35, 0.0))])


def sample(state, start):
    return {
        "position_offset_m": (np.asarray(state["position"]) - start["position"]).tolist(),
        "velocity_mps": state["velocity"],
        "native_grounded": state.get("grounded"),
        "reference_action": state.get("action"),
    }


def compare(level, rom, library, controls, *, reference_library=None, damage=False):
    """Run the controls on both. A run is interrupted by damage unless `damage` allows
    it, and then the health of each is recorded."""
    with SM64Reference(level, rom, "static", library=reference_library) as reference, BatchEnv(
        level, variant="static", library=library
    ) as simulator:
        neutral = np.zeros((1, 5), np.float32)
        for _ in range(120):
            simulator.step(neutral)
            reference.tick(neutral[0])
        starts = (simulator.state(), reference.state())
        if not starts[0]["grounded"] or abs(starts[1]["velocity"][1]) > .01:
            raise RuntimeError("Both controllers need a settled start")
        native, original = [], []
        for action in controls:
            simulator.step(action[None, :])
            reference_input = action.copy()
            reference_input[:2] *= -1
            states = (simulator.state(), reference.tick(reference_input))
            if (
                simulator.terminated[0] or simulator.truncated[0]
                or states[0]["deaths"] != starts[0]["deaths"]
                or not damage
                and any(row["health"] != start["health"] for row, start in zip(states, starts))
            ):
                raise RuntimeError("Damage or termination interrupted a trajectory")
            native.append(sample(states[0], starts[0]))
            original.append(sample(states[1], starts[1]))
            if damage:
                native[-1]["health"], original[-1]["health"] = states[0]["health"], states[1]["health"]
        direction = controls[0, :2]
        if direction.any() and any(
            np.dot(np.asarray(rows[7]["position_offset_m"])[[0, 2]], direction) <= 0
            for rows in (native, original)
        ):
            raise RuntimeError("The controllers did not move along the requested world direction")
        reference_id = {"rom_sha1": reference.rom_sha1, "libsm64_sha256": digest(reference.library_path)}
    return native, original, reference_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument(
        "--physics-from", type=Path, help="Read player_physics and gravity from a level"
    )
    parser.add_argument(
        "--ground-response", action="store_true", help="Apply the calibrated ground response"
    )
    parser.add_argument(
        "--long-jump-response", action="store_true", help="Apply the calibrated long-jump response"
    )
    parser.add_argument(
        "--backflip-response", action="store_true", help="Apply the calibrated backflip response"
    )
    parser.add_argument(
        "--jump-response", action="store_true",
        help="Apply the source response to single, double, triple and side-flip jumps",
    )
    parser.add_argument(
        "--turnaround-motion", action="store_true",
        help="Move through the turnaround with the source heading and speed",
    )
    parser.add_argument(
        "--touchdown-stop", action="store_true",
        help="End the calibrated jumps' horizontal movement at the substep that lands",
    )
    parser.add_argument(
        "--landing-recovery", action="store_true",
        help="Follow the source's landing actions after a calibrated jump",
    )
    parser.add_argument(
        "--walking", action="store_true", help="Walk, brake and stop on flat ground as the source does"
    )
    parser.add_argument(
        "--air-wall-rebound", action="store_true", help="Apply wall rebound during calibrated long jumps"
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--flat-matrix", action="store_true", help="Use an authored flat pad and expanded inputs"
    )
    suite.add_argument(
        "--long-jump-matrix", action="store_true", help="Use the flat pad and vary long-jump inputs"
    )
    suite.add_argument(
        "--air-contact-matrix", action="store_true", help="Test backflips on the pad and long jumps into an authored wall"
    )
    suite.add_argument(
        "--jump-matrix", action="store_true", help="Use the flat pad and vary the ordinary jumps"
    )
    suite.add_argument(
        "--turnaround-matrix", action="store_true", help="Use the flat pad and reverse the stick while running"
    )
    suite.add_argument(
        "--walking-matrix", action="store_true", help="Use the flat pad and vary running, releases and restarts"
    )
    suite.add_argument(
        "--walking-held-out-matrix", action="store_true", help="Further running inputs and pushes into a wall"
    )
    suite.add_argument(
        "--crouch-held-out-matrix", action="store_true", help="Further crouch slides"
    )
    suite.add_argument(
        "--crouch-matrix", action="store_true", help="Crouch slides out of a run"
    )
    suite.add_argument(
        "--crawl-matrix", action="store_true", help="Crouching, crawling and standing up"
    )
    suite.add_argument(
        "--crawl-held-out-matrix", action="store_true", help="Further crouching and crawling"
    )
    suite.add_argument(
        "--fall-matrix", action="store_true", help="Walking off authored ledges"
    )
    suite.add_argument(
        "--wall-matrix", action="store_true", help="Jumping, kicking and walking into walls"
    )
    suite.add_argument(
        "--wall-held-out-matrix", action="store_true", help="Further walls"
    )
    suite.add_argument(
        "--pound-matrix", action="store_true", help="Ground pounds and what follows them"
    )
    suite.add_argument(
        "--pound-held-out-matrix", action="store_true", help="Further ground pounds"
    )
    suite.add_argument(
        "--ledge-matrix", action="store_true", help="Ledge grabs, hanging and climbing"
    )
    suite.add_argument(
        "--ledge-held-out-matrix", action="store_true", help="Further ledge grabs"
    )
    suite.add_argument(
        "--fall-damage-matrix", action="store_true", help="Falls that hurt"
    )
    suite.add_argument(
        "--fall-damage-held-out-matrix", action="store_true", help="Further falls that hurt"
    )
    suite.add_argument(
        "--mesh-edge-matrix", action="store_true", help="Walking at edges made of triangles"
    )
    suite.add_argument(
        "--mesh-edge-held-out-matrix", action="store_true", help="Further walks at triangle edges"
    )
    suite.add_argument(
        "--fall-held-out-matrix", action="store_true", help="Further walks off ledges"
    )
    suite.add_argument(
        "--long-landing-matrix", action="store_true", help="Use the flat pad and vary the inputs around long-jump landings"
    )
    suite.add_argument(
        "--landing-matrix", action="store_true", help="Use the flat pad and vary the inputs around touchdowns"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output path")
    if args.landing_recovery and not args.turnaround_motion:
        parser.error("--landing-recovery requires --turnaround-motion")
    if args.walking and not args.landing_recovery:
        parser.error("--walking requires --landing-recovery")
    if args.touchdown_stop and not (
        args.jump_response or args.long_jump_response or args.backflip_response
    ):
        parser.error("--touchdown-stop requires a calibrated jump response")
    if args.air_wall_rebound and not args.long_jump_response:
        parser.error("--air-wall-rebound requires --long-jump-response")
    if args.turnaround_motion and not (args.jump_response and args.ground_response):
        parser.error("--turnaround-motion requires --jump-response and --ground-response")
    level = ROOT / "levels/ttc_sm64_static.json"
    use_pad = (
        args.flat_matrix or args.long_jump_matrix or args.air_contact_matrix or args.jump_matrix
        or args.turnaround_matrix or args.landing_matrix or args.long_landing_matrix
        or args.walking_matrix or args.walking_held_out_matrix or args.crouch_matrix
        or args.crouch_held_out_matrix or args.crawl_matrix or args.crawl_held_out_matrix
        or args.fall_matrix or args.fall_held_out_matrix or args.wall_matrix
        or args.wall_held_out_matrix or args.pound_matrix or args.pound_held_out_matrix
        or args.ledge_matrix or args.ledge_held_out_matrix or args.fall_damage_matrix
        or args.fall_damage_held_out_matrix or args.mesh_edge_matrix or args.mesh_edge_held_out_matrix
    )
    library = _find_library(args.native_library)
    responses = {
        name: parameters for name, parameters, enabled in (
            ("ground_response", MEASURED_GROUND_RESPONSE, args.ground_response),
            ("long_jump_response", MEASURED_LONG_JUMP_RESPONSE, args.long_jump_response),
            ("backflip_response", MEASURED_BACKFLIP_RESPONSE, args.backflip_response),
            ("jump_response", MEASURED_JUMP_RESPONSE, args.jump_response),
            ("air_wall_rebound", MEASURED_AIR_WALL_REBOUND, args.air_wall_rebound),
            ("n64_turnaround_motion", True, args.turnaround_motion),
            ("n64_touchdown_stop", True, args.touchdown_stop),
            ("n64_landing_recovery", True, args.landing_recovery),
            ("n64_walking", True, args.walking),
        ) if enabled
    }
    report = {
        "native_sha256": digest(library),
        "settle_controls": 120,
        "control_rate_hz": 30,
        "reference_stick_multiplier": [-1, -1],
        "results": [],
    }
    with TemporaryDirectory(prefix="mario-rl-ground-") as temporary:
        wall_level = None
        if use_pad or args.physics_from or responses:
            document = flat_pad() if use_pad else json.loads(level.read_bytes())
            if args.physics_from:
                parameters = json.loads(args.physics_from.read_bytes())
                document["player_physics"] = parameters["player_physics"]
                document["gravity"] = parameters["gravity"]
                report["physics_from_sha256"] = digest(args.physics_from)
            if responses:
                document["player_physics"] = {
                    **(document.get("player_physics") or {}),
                    **responses,
                }
            level = Path(temporary) / "level.json"
            level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf8")
            report["ground_response"] = (document.get("player_physics") or {}).get("ground_response")
            report.update(responses)
            if args.air_contact_matrix or args.walking_held_out_matrix:
                wall = {"id": "wall", "position": [6.75, 3, 0], "size": [0.5, 6, 40]}
                document["platforms"].append(wall)
                wall_level = Path(temporary) / "wall.json"
                wall_level.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf8")
                report["authored_wall_level_sha256"] = digest(wall_level)
        report["level_sha256"] = digest(level)
        report["geometry"] = "authored flat pad" if use_pad else "TTC static entrance"
        ledges = {}
        if args.fall_matrix or args.fall_held_out_matrix:
            report["geometry"] = "authored flat pad with a raised start"
        if args.wall_matrix or args.wall_held_out_matrix:
            report["geometry"] = "authored flat pad with upright walls"
        if args.air_contact_matrix:
            cases = air_contact_schedules()
        elif args.long_jump_matrix:
            cases = long_jump_schedules()
        elif args.flat_matrix:
            cases = flat_schedules()
        elif args.jump_matrix:
            cases = jump_schedules()
        elif args.turnaround_matrix:
            cases = turnaround_schedules()
        elif args.landing_matrix:
            cases = landing_schedules()
        elif args.long_landing_matrix:
            cases = long_landing_schedules()
        elif args.walking_matrix:
            cases = walking_schedules()
        elif args.walking_held_out_matrix:
            cases = walking_held_out_schedules()
        elif args.crouch_matrix:
            cases = crouch_schedules()
        elif args.crouch_held_out_matrix:
            cases = crouch_held_out_schedules()
        elif args.crawl_matrix:
            cases = crawl_schedules()
        elif args.crawl_held_out_matrix:
            cases = crawl_held_out_schedules()
        elif (args.pound_matrix or args.pound_held_out_matrix or args.ledge_matrix
              or args.ledge_held_out_matrix or args.fall_damage_matrix
              or args.fall_damage_held_out_matrix or args.mesh_edge_matrix
              or args.mesh_edge_held_out_matrix):
            report["geometry"] = "authored flat pad, with walls, blocks or a raised start"
            cases = []
            rows = (mesh_edge_schedules() if args.mesh_edge_matrix else
                    mesh_edge_held_out_schedules() if args.mesh_edge_held_out_matrix else
                    fall_damage_schedules() if args.fall_damage_matrix else
                    fall_damage_held_out_schedules() if args.fall_damage_held_out_matrix else
                    pound_schedules() if args.pound_matrix else
                    pound_held_out_schedules() if args.pound_held_out_matrix else
                    ledge_grab_schedules() if args.ledge_matrix else ledge_grab_held_out_schedules())
            for name, geometry, controls in rows:
                built = geometry_pad(geometry)
                if built is None:
                    cases.append((name, controls))
                    continue
                built["player_physics"] = document.get("player_physics")
                built["gravity"] = document["gravity"]
                ledges[name] = Path(temporary) / f"{name}.json"
                ledges[name].write_text(json.dumps(built, sort_keys=True) + "\n", encoding="utf8")
                cases.append((name, controls))
        elif args.wall_matrix or args.wall_held_out_matrix:
            cases = []
            rows = wall_schedules() if args.wall_matrix else wall_held_out_schedules()
            for name, walls, controls in rows:
                walled = walled_pad(walls)
                walled["player_physics"] = document.get("player_physics")
                walled["gravity"] = document["gravity"]
                ledges[name] = Path(temporary) / f"{name}.json"
                ledges[name].write_text(json.dumps(walled, sort_keys=True) + "\n", encoding="utf8")
                cases.append((name, controls))
        elif args.fall_matrix or args.fall_held_out_matrix:
            cases = []
            rows = fall_schedules() if args.fall_matrix else fall_held_out_schedules()
            for name, (height, edge), controls in rows:
                ledge = ledge_pad(height, edge)
                ledge["player_physics"] = document.get("player_physics")
                ledge["gravity"] = document["gravity"]
                ledges[name] = Path(temporary) / f"{name}.json"
                ledges[name].write_text(json.dumps(ledge, sort_keys=True) + "\n", encoding="utf8")
                cases.append((name, controls))
        else:
            cases = (
                (name, controls)
                for direction in ([1, 0], [0, 1])
                for name, controls in schedules(direction).items()
            )
        for name, controls in cases:
            case_level = wall_level if wall_level is not None and name.startswith("wall_") else level
            case_level = ledges.get(name, case_level)
            native, original, reference_id = compare(
                case_level, args.rom, library, controls, reference_library=args.reference_library,
                damage=args.fall_damage_matrix or args.fall_damage_held_out_matrix,
            )
            report.update(reference_id)
            row = {
                "case": name, "direction": controls[0, :2].tolist(), "actions": controls.tolist(),
                "simulator": native, "libsm64": original,
            }
            if name in ledges:
                row["ledge_level_sha256"] = digest(ledges[name])
            report["results"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
