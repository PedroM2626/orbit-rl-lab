"""Read N64 Mario launch constants from a local decompilation checkout.

This parameter adapter does not port the complete action graph, collisions,
air steering, button-release response or slope-dependent walking behavior.
"""

import hashlib
import math
from pathlib import Path
import re


def from_source(source, scale=0.01):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Player unit scale must be positive and finite")
    source = Path(source)
    paths = [
        source / "src/game" / name
        for name in ("mario.c", "mario_step.c", "mario_actions_moving.c")
    ]
    mario, step, moving = [p.read_text(encoding="utf8") for p in paths]

    def one(pattern, text):
        match = re.search(pattern, text, re.S)
        if match is None:
            raise ValueError(f"Unsupported SM64 source: expected {pattern}")
        return match

    def launch(action):
        block = one(r"case " + action + r":(.*?)break;", mario).group(1)
        values = one(
            r"set_mario_y_vel_based_on_fspeed\(m, ([\d.]+)f, ([\d.]+)f\)", block
        )
        return tuple(float(x) for x in values.groups())

    launches = [
        launch(action) for action in ("ACT_JUMP", "ACT_DOUBLE_JUMP", "ACT_TRIPLE_JUMP")
    ]
    unit_speed = scale * 30
    gravity = 4 * scale * 30**2
    # Guard the remaining state constants before applying this adapter to a
    # different or modified source revision.
    one(r"m->vel\[1\] -= 4\.0f;\s*if \(m->vel\[1\] < -75\.0f\)", step)
    one(r"m->action == ACT_LONG_JUMP.*?m->vel\[1\] -= 2\.0f", step)
    one(r"maxTargetSpeed = 32\.0f", moving)
    one(r"m->forwardVel > 20\.0f.*?ACT_TRIPLE_JUMP", mario)
    one(r"4, 5, ACT_FREEFALL, ACT_JUMP_LAND_STOP", moving)
    one(r"m->forwardVel \*= 1\.5f\) > 48\.0f", mario)
    params = {
        "run_speed": 32 * unit_speed,
        "jump_speeds": [v * unit_speed for v, _ in launches],
        "jump_run_factors": [factor for _, factor in launches],
        "jump_horizontal_factor": 0.8,
        "triple_min_speed": 20 * unit_speed,
        "combo_min_speed": 0,
        "combo_seconds": 5 / 30,
        "combo_from_landing": True,
        "backflip_speed": launch("ACT_BACKFLIP")[0] * unit_speed,
        "backflip_horizontal": 16 * unit_speed,
        "sideflip_speed": launch("ACT_SIDE_FLIP")[0] * unit_speed,
        "sideflip_horizontal": 8 * unit_speed,
        "wall_jump_speed": launch("ACT_WALL_KICK_AIR")[0] * unit_speed,
        "wall_jump_horizontal": 24 * unit_speed,
        "long_jump_speed": launch("ACT_LONG_JUMP")[0] * unit_speed,
        "long_jump_forward": 48 * unit_speed,
        "long_jump_multiplier": 1.5,
        "long_jump_gravity_scale": 0.5,
        "long_jump_preserve_speed": True,
        "terminal_speed": 75 * unit_speed,
    }
    evidence = {
        "kind": "source_parameter_adapter_not_original_controller",
        "unit_metres": scale,
        "frames_per_second": 30,
        "files": [
            {
                "path": p.relative_to(source).as_posix(),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in paths
        ],
        "functions": [
            "set_mario_action_airborne",
            "set_jump_from_landing",
            "apply_gravity",
            "common_landing_cancels",
            "update_walking_speed",
        ],
        "notice": "Launch constants, combo window and ordinary/long-jump gravity from source. Native collision, steering, button-release behavior and the remaining state graph are reference behavior.",
    }
    return params, gravity, evidence
