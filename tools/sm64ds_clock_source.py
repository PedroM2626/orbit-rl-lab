"""The pinned DS decompilation files behind the Tick Tock Clock mechanism state machines."""

SOURCE = {
    "repository": "tangosdev/sm64ds-decomp",
    "commit": "f7995e8211742ddb706266241a373e661ad4ada5",
    # Git blob ids at the pinned commit.
    "files": {
        "src/game/actors/d_a_obj_ct_kaitendai.cpp": "b2caa7e7328291eae7e8104cadef88440f03584c",
        "src/game/actors/d_a_obj_ct_mecha03.cpp": "ac6f0d1848bd15f1776461f5a6340c30d9569a6e",
        "src/game/actors/d_a_obj_ct_mecha04.cpp": "de46cc69cd22af6a557c02038a298c3a951bc453",
        "src/game/actors/d_a_obj_ct_mecha05.cpp": "24a33ea1fdfbd5091800d79fe850c5f004f92390",
        "src/game/actors/d_a_obj_ct_mecha09.cpp": "ee8b2413261832df5527ce65dbcde3fff4e74bfd",
        "src/game/actors/d_a_obj_ct_mecha10.cpp": "1b340147895a6c277b3ddc4b78dc58452555e756",
        "src/game/actors/d_a_obj_ct_mecha11.cpp": "942190966220d2980cc872a6e85b7de5cc73a189",
        "src/game/actors/d_a_obj_ct_rotate_block.cpp": "ecddcb13dbd7a9905e8bf3bd2cfa445e25b5d8cd",
        "src/RandomIntInternal.c": "5b3792e0904311a63e1cedec6986ccf32b08cb0a",
        "src/ApproachAngle.cpp": "0b5ddae48cfe27f9c2c4a713e72f806fd9954292",
        "src/DecIfAbove0_Short.c": "12996caf7a0efacfd02b73c0794ed2b2f446659b",
    },
}
NOTICE = (
    "Each mechanism runs its source Behavior method at 30 Hz with the ROM's table values. The random "
    "clock draws from one RNG stream per episode, seeded from the environment seed and shared with the "
    "DS Thwomps. The original draws in actor update order and skips belts that are off screen; neither "
    "is reproduced. CT_MECHA08 does not occur in this level."
)
