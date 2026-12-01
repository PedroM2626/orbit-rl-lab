"""The Super Mario Galaxy player responses fitted to the game in Dolphin.

Walking and braking, the standing jump and the forward running jump were measured with
Mario and digital input; docs/IMPORT_GALAXY.md has the traces and their limits. The
imported Galaxy courses ship with all three. `compare_dolphin.py` takes a course's
physics without them, so that each comparison states which responses it turns on.
"""

import copy

GROUND_RESPONSE = {
    "start_speed": 0.0,
    "drive": 15.6,
    "drag": 0.28,
    "coast_deceleration": 9.0,
    "brake_deceleration": 36.0,
    "brake_threshold": 4.8,
    "turn_speed": 6.0,
    "activation": {
        "delay": 0.061,
        "rise_time": 0.139,
        "release_controls": 1,
        "release_drag": 6.4,
    },
}

STATIONARY_JUMP_RESPONSE = {
    "launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2.0,
}

RUNNING_JUMP_RESPONSE = {
    "vertical": STATIONARY_JUMP_RESPONSE,
    "drive_acceleration": 4.68,
    "drive_drag": 0.2,
    "release_drive_frames": 2,
    "coast_frames": 10,
    "release_speed_multiplier": 0.98,
}

# What an imported Galaxy course turns on.
COURSE_RESPONSES = {
    "ground_response": GROUND_RESPONSE,
    "stationary_jump_response": STATIONARY_JUMP_RESPONSE,
    "running_jump_response": RUNNING_JUMP_RESPONSE,
}


def add_measured_responses(document):
    """Give an imported Galaxy course the measured responses."""
    document["player_physics"] = {**(document.get("player_physics") or {}), **copy.deepcopy(COURSE_RESPONSES)}
    return document


def without_responses(physics):
    """A course's player physics without any measured response."""
    return {key: value for key, value in (physics or {}).items() if key not in COURSE_RESPONSES}
