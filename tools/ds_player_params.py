"""Mario jump parameter adapter from an owned DS overlay and matched source.

Only the three launch-table entries are extracted from ROM. Other constants
below follow daPly_c's Mario states, not a port of its complete state machine.
"""

import hashlib
import math
import struct

SOURCE_REVISION = "e29f4f2b4dcee20c50d8515196a2bba345ca965e"
SOURCE = (
    "https://github.com/tangosdev/sm64ds-decomp/blob/"
    + SOURCE_REVISION
    + "/src/game/player/d_a_ply_methods.cpp"
)


def from_overlay(data, scale=10.0):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Player unit scale must be positive and finite")
    pattern = struct.pack("<3i", 0x2A000, 0x34000, 0x45000)
    offsets = []
    at = 0
    while True:
        at = data.find(pattern, at)
        if at < 0:
            break
        offsets.append(at)
        at += 1
    if len(offsets) != 1:
        raise ValueError(f"Expected one DS jump-speed table, found {len(offsets)}")
    unit = scale / 1000
    speed = unit * 30
    launch = struct.unpack_from("<3i", data, offsets[0])
    params = {
        "run_speed": 32 * speed,
        "jump_speeds": [n / 4096 * speed for n in launch],
        "jump_run_factor": 0.25,
        "jump_horizontal_factor": 0xCCC / 4096,
        "triple_min_speed": 20 * speed,
        "combo_min_speed": 0,
        "combo_seconds": 8 / 30,
        "combo_from_landing": True,
        "backflip_speed": 62 * speed,
        "backflip_horizontal": 16 * speed,
        "sideflip_speed": 62 * speed,
        "sideflip_horizontal": 8 * speed,
        "wall_jump_speed": 62 * speed,
        "wall_jump_horizontal": 24 * speed,
        "long_jump_speed": 30 * speed,
        "long_jump_forward": 60 * speed,
        "long_jump_multiplier": 1.5,
        "long_jump_gravity_scale": 0.5,
        "long_jump_preserve_speed": True,
        "terminal_speed": 75 * speed,
    }
    evidence = {
        "overlay_id": 2,
        "jump_table_offset": offsets[0],
        "jump_table_fixed": list(launch),
        "jump_table_sha256": hashlib.sha256(pattern).hexdigest(),
        "source": SOURCE,
        "functions": [
            "St_Jump_Init",
            "St_LongJump_Init",
            "St_BackFlip_Init",
            "St_WallJump_Init",
            "func_ov002_020e0a64",
            "func_ov002_020e1e70",
        ],
        "unit_metres": unit,
        "frames_per_second": 30,
        "notice": "ROM launch table plus decompiled Mario-state constants. Native collision, steering, jump-button response and remaining states are reference behavior; this is not the original DS controller.",
    }
    return params, 4 * unit * 30 * 30, evidence
