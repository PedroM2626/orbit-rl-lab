"""The optional Mario 64 player responses, with the values the libsm64 comparisons measured.

Tick Tock Clock ships with them. The comparison tools take a course's physics
without them, so that each comparison states which responses it turns on.
"""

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

# What an imported Mario 64 course turns on. The walk replaces the air wall rebound.
COURSE_RESPONSES = {
    "ground_response": MEASURED_GROUND_RESPONSE,
    "jump_response": MEASURED_JUMP_RESPONSE,
    "long_jump_response": MEASURED_LONG_JUMP_RESPONSE,
    "backflip_response": MEASURED_BACKFLIP_RESPONSE,
    "n64_turnaround_motion": True,
    "n64_touchdown_stop": True,
    "n64_landing_recovery": True,
    "n64_walking": True,
}
OPTIONAL_KEYS = (*COURSE_RESPONSES, "air_wall_rebound")


def without_responses(physics):
    """A course's measured player physics without any optional response."""
    return {key: value for key, value in physics.items() if key not in OPTIONAL_KEYS}
