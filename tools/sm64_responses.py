"""The optional Mario 64 player responses, with the values the libsm64 comparisons measured.

The imported Mario 64 courses ship with them. The comparison tools take a course's
physics without them, so that each comparison states which responses it turns on.
"""

import copy

try:
    from .sm64_player_params import from_source
except ImportError:
    from sm64_player_params import from_source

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
OPTIONAL_KEYS = (*COURSE_RESPONSES, "air_wall_rebound", "n64_lava_boost")


def add_source_player(document, source, scale=0.01):
    """Give an imported course the source's player figures and gravity, with the responses."""
    parameters, gravity, evidence = from_source(source, scale)
    document["player_physics"] = {**parameters, **copy.deepcopy(COURSE_RESPONSES)}
    document["gravity"] = {"mode": "uniform", "vector": [0, -gravity, 0]}
    document.setdefault("metadata", {})["player_parameter_adapter"] = evidence
    return document


# The approximations the game's own Mario takes the place of.
APPROXIMATIONS = ("n64_turnaround_motion", "n64_touchdown_stop", "n64_landing_recovery", "n64_walking", "n64_jump_release",
                  "n64_lava_boost", "n64_hurt_counter", "n64_flame_burn", "n64_slope_sliding")


def add_game_body(document):
    """Give an imported course the game's own Mario (``player_physics.n64_body``) in place of the approximations."""
    physics = {key: value for key, value in document["player_physics"].items() if key not in APPROXIMATIONS}
    document["player_physics"] = {**physics, "n64_body": True}
    return document


def without_responses(physics):
    """A course's measured player physics without any optional response."""
    return {key: value for key, value in physics.items() if key not in OPTIONAL_KEYS}
