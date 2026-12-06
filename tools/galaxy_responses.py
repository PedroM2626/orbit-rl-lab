"""The Super Mario Galaxy player responses fitted to the game in Dolphin.

Walking and braking, the standing jump and the forward running jump were measured with
Mario and digital input; docs/IMPORT_GALAXY.md has the traces and their limits. The
imported Galaxy courses ship with all three. `compare_dolphin.py` takes a course's
physics without them, so that each comparison states which responses it turns on.
"""

import copy
import math

GALAXY_CRAWL_SPEED = 1.56

# SB4E01 standing walk thresholds and speed fractions, verified against the
# Dolphin tables at 0x806C3480. Drive and onset parameters use the flat-ground
# Twisty Trials traces.
TWISTY_PARTIAL_WALK = {
    "slow_start_below": 0.75,
    "slow_start_delay": 10 / 60,
    "bands": [
        dict(enter_at=enter, release_below=release, drive=drive, drag=drag,
             delay=delay, rise_time=rise, speed_fraction=cap)
        for enter, release, drive, drag, delay, rise, cap in (
            (0.15, 0.02, 4.421179, 3.79358, 0.043524, 0.217513, 0.15),
            (0.3, 0.2, 7.371989, 3.748842, 0.049512, 0.204463, 0.25),
            (0.45, 0.4, 12.267142, 3.877403, 0.04423, 0.217487, 0.4),
            (0.6, 0.5, 16.054749, 4.081562, 0.057841, 0.2007, 0.5),
            (0.7, 0.65, 19.877617, 4.212636, 0.060531, 0.199443, 0.6),
            (0.85, 0.75, 17.353099, 2.602513, 0.063286, 0.167638, 0.8),
            (0.99, 0.98, 22, 2.6, 0.061, 0.17, 1),
        )
    ],
}

GROUND_RESPONSE = {
    "start_speed": 0.0,
    "drive": 22.0,
    "drag": 2.6,
    "top_speed": 7.8,
    # A landing after a jump turns the speed v into 1.24 v - 2.16 (m/s), measured after running jumps.
    "landing_map": [1.24, -2.16],
    # A spin on the ground holds a standing Mario for 18 controls after the press and slows a moving one to 3.93 m/s,
    # keeping 0.86 of the excess a control (Twisty Trials, Dolphin).
    "spin": {"controls": 18, "speed": 3.93, "relax": 0.86},
    # A stick turned against a run swings the heading in these steps (degrees a control, from the first control
    # of the turn) and does not slow the run down: 90 degrees takes 8 to 9 controls, 180 degrees 13 (Dolphin).
    "crouch_keeps_run_above": 4.0,
    "turn": {"min_speed": 3.0, "steps": [math.radians(d) for d in (6, 10, 10, 11, 12, 14, 15, 16, 17, 17, 18, 18)]},
    "coast_deceleration": 9.0,
    "brake_deceleration": 36.0,
    "brake_threshold": 4.8,
    "turn_speed": 6.0,
    "activation": {
        "delay": 0.061,
        "rise_time": 0.17,
        "release_controls": 1,
        "release_drag": 6.4,
    },
}

STATIONARY_JUMP_RESPONSE = {
    "launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2.0,
}

RUNNING_JUMP_RESPONSE = {
    "vertical": STATIONARY_JUMP_RESPONSE,
    "drive_acceleration": 3.87,
    "drive_drag": 0.0,
    "release_drive_frames": 2,
    "coast_frames": 10,
    "release_speed_multiplier": 0.98,
    # Measured on a flat floor after run-ups of 4 to 16 controls (Twisty Trials, Dolphin): the stick
    # adds 0.129 m/s a control on the way up, the control the jump turns downward adds 1.09 more, and
    # on the way down the speed relaxes toward 3.93 m/s by 4% a control. With the stick let go the
    # speed holds until the jump turns downward and then falls 0.153 m/s a control.
    "apex_boost": 1.09,
    "descent_rate": 0.04,
    "descent_target": 3.93,
    "release_deceleration": 0.153,
}

# Pressing jump up to three controls after a landing makes a higher jump: it leaves at 15.6 m/s, and
# the next press is an ordinary jump again (Twisty Trials, Dolphin: no triple jump was seen).
DOUBLE_JUMP_RESPONSE = {**STATIONARY_JUMP_RESPONSE, "launch_speed": 15.6}

# The first spin of a flight lifts Mario: from the control after the press the vertical speed is
# 7.05 m/s, 0.3 less each control for 11 controls, then 3.27, 1.14 and -0.78, and gravity takes over
# from -1.62 (Dolphin, sweet-sweet and twisty states; docs/IMPORT_GALAXY.md).
AIR_SPIN_RESPONSE = {
    "lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
    "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.62,
}

# What an imported Galaxy course turns on.
# Moves measured in Dolphin (2 December 2026). The backflip leaves one control after its press, keeps its 3 m/s back
# for 8 controls and then loses 3.9% a control. The long jump's launch control rises 19.5 cm and runs 8.2 cm less than
# a whole control, and with the stick held it gains 0.126 m/s a control going up and loses 0.108 going down. The ground pound's press control falls 18.4 cm, it hangs for 7 controls and then falls at 12, 59.3,
# 100.9, 136.1 cm a control, each step 85% of the one before the gain of the last, (the table goes on that way).
POUND_FALL_CM = [12.0, 59.3, 100.9, 136.1]
for _ in range(8):
    POUND_FALL_CM.append(POUND_FALL_CM[-1] + (POUND_FALL_CM[-1] - POUND_FALL_CM[-2]) * 0.85)
TWISTY_LONG_JUMP_SPIN = {
    "initial_speed": 1.575,
    "acceleration_per_control": 0.2147,
    "max_speed": 3.6,
    "tail_acceleration_per_control": 0.46,
    "coast_multiplier": 0.995,
}

GALAXY_MOVES = {
    "backflip_delay": 1,
    "backflip_hold": 8,
    "backflip_decay": 0.961,
    "long_jump_lag": 0.195,
    "long_jump_lag_forward": 0.082,
    "long_jump_rise_gain": 0.126,
    "long_jump_fall_loss": 0.108,
    "pound_press_speed": 18.4 * 0.3,
    "pound_hang_controls": 7,
    "pound_fall": [round(cm * 0.3, 4) for cm in POUND_FALL_CM],
}

# First falling Wii frame, relative to the frame where Z is first pressed.
GALAXY_POUND_TIMING = {
    "BeltConveyerExGalaxy": {"pound_fall_frame": 17},
    "SecretAthleticGalaxy": {"pound_fall_frame": 18, "pound_spin_fall_frame": 43},
}

COURSE_RESPONSES = {
    "ground_response": GROUND_RESPONSE,
    "galaxy_moves": GALAXY_MOVES,
    "stationary_jump_response": STATIONARY_JUMP_RESPONSE,
    "running_jump_response": RUNNING_JUMP_RESPONSE,
    "air_spin_response": AIR_SPIN_RESPONSE,
    "double_jump_response": DOUBLE_JUMP_RESPONSE,
    # Flights without a response of their own fall at 32.4 m/s^2 (the level's 28 times 1.157); the long
    # jump at 17.1, leaves at 9.5 m/s and 10 m/s whatever the run; the backflip at 19.47 m/s and 3 m/s back.
    "air_gravity_scale": 32.4 / 28.0,
    "long_jump_speed": 9.5,
    "long_jump_forward": 10.0,
    "long_jump_multiplier": 0.0,
    "long_jump_preserve_speed": True,
    "long_jump_gravity_scale": 17.1 / 28.0,
    "backflip_speed": 19.47,
    "backflip_horizontal": 3.0,
    "combo_seconds": 0.14,
    "combo_from_landing": True,
    "combo_min_speed": 0.0,
}


def add_measured_responses(document):
    """Give an imported Galaxy course the measured responses."""
    document["player_physics"] = {**(document.get("player_physics") or {}), **copy.deepcopy(COURSE_RESPONSES)}
    return document


def without_responses(physics):
    """A course's player physics without any measured response."""
    return {key: value for key, value in (physics or {}).items() if key not in COURSE_RESPONSES}
