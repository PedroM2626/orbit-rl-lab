"""The Super Mario Galaxy player responses fitted to the game in Dolphin.

Walking and braking, the standing jump and the forward running jump were measured with
Mario and digital input; docs/IMPORT_GALAXY.md has the traces and their limits. The
imported Galaxy courses ship with all three. `compare_dolphin.py` takes a course's
physics without them, so that each comparison states which responses it turns on.
"""

import copy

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
COURSE_RESPONSES = {
    "ground_response": GROUND_RESPONSE,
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
