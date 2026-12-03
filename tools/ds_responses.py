"""The Super Mario 64 DS player responses fitted to the game in DeSmuME.

`measure_sm64ds.py` recorded Mario's walk, run and jumps; docs/IMPORT_DS.md has the
numbers and the limits. The figures here are the ones that recording gives, in metres
and seconds: a game unit per control is 0.3 m/s and a unit per control squared 9 m/s^2.
Anything the recording did not cover keeps a value taken from the Mario 64 responses and
is marked as such. No imported DS course turns them on yet; `compare_sm64ds_moves.py`
takes a course's physics with and without them.
"""

import copy

UNIT_SPEED = 0.3
UNIT_ACCELERATION = 9.0

# Walking gains one unit a control up to 9, starting a control after the pad, and loses one
# when the pad is let go, three controls after it. Running gains one a control up to 36;
# letting go drops it to 13.4 and then loses 0.7 a control. A pad turned around at a run
# brakes 2.8 a control and leaves the facing alone. The turn speed was not measured.
GROUND_RESPONSE = {
    "start_speed": 0.0,
    "drive": 1.0 * UNIT_ACCELERATION,
    "drag": 0.0,
    "top_speed": 36.0 * UNIT_SPEED,
    "coast_deceleration": 1.0 * UNIT_ACCELERATION,
    "brake_deceleration": 0.7 * UNIT_ACCELERATION,
    "brake_threshold": 13.4 * UNIT_SPEED,
    "release_cap": 13.4 * UNIT_SPEED,
    "reverse_deceleration": 2.8 * UNIT_ACCELERATION,
    "start_delay_controls": 1,
    "release_delay_controls": 3,
    # After a landing the first control keeps the speed, the next two slow it by 4 down to
    # 28.8 with the pad held (down to nothing without it, and on until it stops).
    "landing": {"hold_controls": 2, "speed_limit": 28.8 * UNIT_SPEED, "deceleration": 4.0 * UNIT_ACCELERATION},
    # Two controls of crouch before a long jump leave the run alone.
    "crouch_keeps_speed": True,
    "turn_speed": 6.0,
}

# One gravity step a control: 4 units, 3.25 while rising with the button held and 8 once
# it is let go.
DISCRETE_GRAVITY = {"held_rising": 3.25 / 4.0, "released_rising": 8.0 / 4.0}

# A jump in the air gains 1.3 a control with the pad held and loses 0.5 without it, up to
# 29.7. The sideways speed was not measured: it is the Mario 64 figure.
AIR_JUMP_RESPONSE = {
    "drive": 1.3 * UNIT_ACCELERATION,
    "coast_deceleration": 0.5 * UNIT_ACCELERATION,
    "limit_deceleration": 0.0,
    "forward_threshold": 1000.0,
    "reverse_threshold": 1000.0,
    "lateral_speed": 3.0,
    "forward_limit": 29.7 * UNIT_SPEED,
}

# A backflip loses 0.5 a control. Its drive and sideways speed were not measured: they
# are the jump's.
BACKFLIP_RESPONSE = {key: value for key, value in AIR_JUMP_RESPONSE.items() if key != "forward_limit"}

# A long jump held to the pad loses 0.68 a control, and 0.85 more above about 50.5 (a fit,
# within 0.22 units of the recorded speed). The recorded speed slows a little more each
# control. Its drive was not measured; the sideways speed is the Mario 64 figure.
LONG_JUMP_RESPONSE = {
    "drive": 0.0,
    "coast_deceleration": 0.68 * UNIT_ACCELERATION,
    "limit_deceleration": 0.85 * UNIT_ACCELERATION,
    "forward_threshold": 50.5 * UNIT_SPEED,
    "reverse_threshold": 1000.0,
    "lateral_speed": 3.0,
}

# A side flip leaves at 8 and gains 1.5 a control up to 15.5, then keeps between 14 and 15.5:
# 2 of drive, 0.5 of drag and 2 more above 15.75. It runs the same both ways, so it has both
# thresholds.
SIDE_FLIP_RESPONSE = {
    "drive": 2.0 * UNIT_ACCELERATION,
    "coast_deceleration": 0.5 * UNIT_ACCELERATION,
    "limit_deceleration": 2.0 * UNIT_ACCELERATION,
    "forward_threshold": 15.75 * UNIT_SPEED,
    "reverse_threshold": 15.75 * UNIT_SPEED,
    "reverse_limit_deceleration": 2.0 * UNIT_ACCELERATION,
    "lateral_speed": 3.0,
}

# The run reaches 36 units (the ground response's `top_speed`; the plain `run_speed` stays
# the ROM's, which the other characters use) and a jump keeps 0.8 of the speed, where the
# ROM figure gives 0.7998: the difference is under 0.01 units.

# A ground pound in the air: gravity acts on a standstill on the control of the press, 12 controls rise at 6 units
# without gravity, one more control is gravity on a standstill, then the fall leaves at 50 and speeds up 4 a control.
GROUND_POUND_RESPONSE = {"hop_controls": 12, "rise_speed": 6.0 * UNIT_SPEED, "fall_speed": 50.0 * UNIT_SPEED}

COURSE_RESPONSES = {
    "ground_response": GROUND_RESPONSE,
    "discrete_gravity": DISCRETE_GRAVITY,
    "air_jump_response": AIR_JUMP_RESPONSE,
    "side_flip_response": SIDE_FLIP_RESPONSE,
    "backflip_response": BACKFLIP_RESPONSE,
    "long_jump_response": LONG_JUMP_RESPONSE,
}

# A later step than the others (`tools/ds_pound_evidence.py`): the Mario routes were searched again with it on.
OPTIONAL_RESPONSES = {"ground_pound_response": GROUND_POUND_RESPONSE}


def add_measured_responses(document, *, ground_pound=True):
    """Give a Super Mario 64 DS course the measured responses, and by default the ground pound."""
    physics = {**(document.get("player_physics") or {}), **copy.deepcopy(COURSE_RESPONSES)}
    if ground_pound:
        physics.update(copy.deepcopy(OPTIONAL_RESPONSES))
    document["player_physics"] = physics
    return document


def without_responses(physics):
    """A course's player physics without any measured response."""
    return {key: value for key, value in (physics or {}).items()
            if key not in COURSE_RESPONSES and key not in OPTIONAL_RESPONSES}
