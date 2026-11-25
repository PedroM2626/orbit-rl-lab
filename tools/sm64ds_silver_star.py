"""Source boundary for the nominal dry DS kind-1 Silver Star adapter."""

SOURCE = {
    "repository": "tangosdev/sm64ds-decomp",
    "commit": "f7995e8211742ddb706266241a373e661ad4ada5",
    "files": {
        "src/game/actors/d_a_star.cpp": "53e43587add46f03b4345365e455f1e2131b2051",
        "src/runtime/actor/d_actor.cpp": "b89eef7117c2469fdfa5616424cb6a758e2cc754",
        "src/runtime/actor/d_enemy_base.cpp": "204eca547c79cb8dd4993daf899baf6cb0341e1a",
        "src/engine/collision/d_bg_ch_actr.cpp": "74792f6a9e82728407a027b32eb01bd6857970c2",
    },
}
NOTICE = (
    "Non-goal Silver Star: nominal dry kind-1 bounce at 30 Hz, integer vertical "
    "acceleration/terminal speed and 15-frame pickup delay. Float horizontal "
    "direction, reference sphere contacts/pickup and below-level recovery; "
    "original fixed-angle trig, CLPS-specific arcs/steep-floor direction, water, "
    "marker/destruction, Yoshi, hit-sensor order, collection/save/visual states "
    "remain unported. Not original-game equivalence."
)
