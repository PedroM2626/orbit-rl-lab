"""Shared cross-game enemy AI catalog mapping SM64, SM64DS, Sunshine, and Galaxy 1/2
enemy classes / macro presets / kinds onto the 42 deterministic behaviors in
`src/sim/actor_ai.rs` and `src/sim/galaxy_enemies.rs`.

Source-specific actors that already have dedicated integrators (`ds_amp`, `ds_throw`,
`ds_flame`, `sm64_bully`, `sm64_bouncing_fireball`, `sms_hamukuri`, `sms_launcher`,
`sms_sambo_head`, `sms_tobi_puku_pad`, `sms_tabe_puku`, `sms_hana_sambo`, or an
existing `galaxy_ai`) are left untouched.
"""

from __future__ import annotations

DEDICATED_FIELDS = (
    "ds_amp",
    "ds_throw",
    "ds_flame",
    "sm64_bully",
    "sm64_bouncing_fireball",
    "sms_hamukuri",
    "sms_launcher",
    "sms_sambo_head",
    "sms_tobi_puku_pad",
    "sms_tabe_puku",
    "sms_hana_sambo",
    "galaxy_ai",
)

# Default AI specs keyed by `src/sim/actor_ai.rs` behavior name
BEHAVIOR_SPECS: dict[str, dict] = {
    "goomba": {"behavior": "goomba", "speed": 3.2, "detect_radius": 14.0, "patrol_radius": 2.5, "turn_rate": 3.0, "stompable": True},
    "koopa": {"behavior": "koopa", "speed": 3.6, "detect_radius": 14.0, "patrol_radius": 3.0, "turn_rate": 3.0, "stompable": True},
    "bobomb": {"behavior": "bobomb", "speed": 3.5, "detect_radius": 14.0, "patrol_radius": 2.5, "turn_rate": 3.0, "stompable": True},
    "spiny": {"behavior": "spiny", "speed": 2.4, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.5, "stompable": False},
    "chuckya": {"behavior": "chuckya", "speed": 3.0, "detect_radius": 14.0, "patrol_radius": 2.5, "turn_rate": 2.2, "stompable": False},
    "whomp": {"behavior": "whomp", "speed": 2.6, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.0, "stompable": False},
    "thwomp": {"behavior": "thwomp", "speed": 3.5, "detect_radius": 12.0, "patrol_radius": 3.2, "turn_rate": 1.0, "stompable": False},
    "crusher": {"behavior": "crusher", "speed": 3.5, "detect_radius": 12.0, "patrol_radius": 3.2, "turn_rate": 1.0, "stompable": False},
    "piranha": {"behavior": "piranha", "speed": 3.2, "detect_radius": 10.0, "patrol_radius": 1.8, "turn_rate": 2.0, "stompable": True},
    "pokey": {"behavior": "pokey", "speed": 2.8, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.0, "stompable": False},
    "chomp": {"behavior": "chomp", "speed": 5.5, "detect_radius": 12.0, "patrol_radius": 4.0, "turn_rate": 3.0, "stompable": False},
    "bully": {"behavior": "bully", "speed": 3.8, "detect_radius": 14.0, "patrol_radius": 3.0, "turn_rate": 2.5, "stompable": False},
    "swoop": {"behavior": "swoop", "speed": 4.5, "detect_radius": 15.0, "patrol_radius": 2.5, "turn_rate": 3.0, "stompable": True},
    "fly_guy": {"behavior": "fly_guy", "speed": 4.0, "detect_radius": 15.0, "patrol_radius": 3.0, "turn_rate": 2.5, "stompable": True},
    "skeeter": {"behavior": "skeeter", "speed": 4.2, "detect_radius": 14.0, "patrol_radius": 3.5, "turn_rate": 2.5, "stompable": True},
    "spider": {"behavior": "spider", "speed": 3.8, "detect_radius": 14.0, "patrol_radius": 2.2, "turn_rate": 3.0, "stompable": True},
    "fish": {"behavior": "fish", "speed": 3.2, "detect_radius": 12.0, "patrol_radius": 3.5, "turn_rate": 2.0, "stompable": False},
    "shark": {"behavior": "shark", "speed": 4.0, "detect_radius": 16.0, "patrol_radius": 5.0, "turn_rate": 1.8, "stompable": False},
    "eel": {"behavior": "eel", "speed": 3.5, "detect_radius": 14.0, "patrol_radius": 3.5, "turn_rate": 2.0, "stompable": False},
    "gesso": {"behavior": "gesso", "speed": 4.5, "detect_radius": 15.0, "patrol_radius": 3.5, "turn_rate": 2.5, "stompable": True},
    "mole": {"behavior": "mole", "speed": 3.0, "detect_radius": 12.0, "patrol_radius": 1.5, "turn_rate": 2.0, "stompable": True},
    "hopper": {"behavior": "hopper", "speed": 3.6, "detect_radius": 14.0, "patrol_radius": 2.0, "turn_rate": 2.5, "stompable": True},
    "rolling": {"behavior": "rolling", "speed": 5.0, "detect_radius": 12.0, "patrol_radius": 4.0, "turn_rate": 1.0, "stompable": False},
    "lava_bubble": {"behavior": "lava_bubble", "speed": 4.0, "detect_radius": 10.0, "patrol_radius": 3.0, "turn_rate": 1.0, "stompable": False},
    "amp": {"behavior": "amp", "speed": 3.2, "detect_radius": 10.0, "patrol_radius": 2.2, "turn_rate": 1.0, "stompable": False},
    "wiggler": {"behavior": "wiggler", "speed": 3.4, "detect_radius": 15.0, "patrol_radius": 3.0, "turn_rate": 2.5, "stompable": True},
    "ghost": {"behavior": "ghost", "speed": 3.2, "detect_radius": 16.0, "patrol_radius": 2.5, "turn_rate": 2.0, "stompable": False},
    "mimic": {"behavior": "mimic", "speed": 4.0, "detect_radius": 9.0, "patrol_radius": 2.0, "turn_rate": 2.5, "stompable": False},
    "boss": {"behavior": "boss", "speed": 3.8, "detect_radius": 20.0, "patrol_radius": 4.0, "turn_rate": 2.2, "stompable": False},
    "turtle_boss": {"behavior": "turtle_boss", "speed": 4.2, "detect_radius": 22.0, "patrol_radius": 4.0, "turn_rate": 2.4, "stompable": False},
    "king_bobomb": {"behavior": "king_bobomb", "speed": 3.4, "detect_radius": 18.0, "patrol_radius": 3.5, "turn_rate": 2.0, "stompable": False},
    "eyeball": {"behavior": "eyeball", "speed": 0.0, "detect_radius": 12.0, "patrol_radius": 0.0, "turn_rate": 3.0, "stompable": False},
    "manta": {"behavior": "manta", "speed": 3.6, "detect_radius": 16.0, "patrol_radius": 4.0, "turn_rate": 2.0, "stompable": False},
    "penguin": {"behavior": "penguin", "speed": 3.0, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.5, "stompable": True},
    "urchin": {"behavior": "urchin", "speed": 1.8, "detect_radius": 10.0, "patrol_radius": 1.8, "turn_rate": 1.0, "stompable": False},
    "karon": {"behavior": "karon", "speed": 2.8, "detect_radius": 14.0, "patrol_radius": 3.0, "turn_rate": 2.0, "stompable": True},
    "punching_kinoko": {"behavior": "punching_kinoko", "speed": 3.0, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.2, "stompable": True},
    "lakitu": {"behavior": "lakitu", "speed": 4.0, "detect_radius": 18.0, "patrol_radius": 4.5, "turn_rate": 2.0, "stompable": True},
    "telesa": {"behavior": "telesa", "speed": 3.4, "detect_radius": 18.0, "patrol_radius": 0.0, "turn_rate": 2.0, "stompable": False},
    "kameck": {"behavior": "kameck", "speed": 2.5, "detect_radius": 24.0, "patrol_radius": 3.0, "turn_rate": 2.0, "stompable": True},
    "homing_killer": {"behavior": "homing_killer", "speed": 7.5, "detect_radius": 22.0, "patrol_radius": 0.0, "turn_rate": 1.6, "stompable": False},
    "magnum_killer": {"behavior": "magnum_killer", "speed": 6.0, "detect_radius": 28.0, "patrol_radius": 0.0, "turn_rate": 0.6, "stompable": False},
}

# Substring patterns matched against enemy source class / preset / behavior / kind
_NAME_TO_BEHAVIOR: tuple[tuple[str, str], ...] = (
    ("king_bobomb", "king_bobomb"),
    ("kingbobomb", "king_bobomb"),
    ("koopavs", "turtle_boss"),
    ("bowser", "turtle_boss"),
    ("whomp", "whomp"),
    ("thwomp", "thwomp"),
    ("dossun", "thwomp"),
    ("grindel", "crusher"),
    ("spindel", "rolling"),
    ("chuckya", "chuckya"),
    ("bully", "bully"),
    ("piranha", "piranha"),
    ("pakkun", "piranha"),
    ("pokey", "pokey"),
    ("sambo", "pokey"),
    ("chomp", "chomp"),
    ("wanwan", "chomp"),
    ("swoop", "swoop"),
    ("basabasa", "swoop"),
    ("fly_guy", "fly_guy"),
    ("flyguy", "fly_guy"),
    ("skeeter", "skeeter"),
    ("scuttlebug", "spider"),
    ("spider", "spider"),
    ("unagi", "eel"),
    ("eel", "eel"),
    ("sushi", "shark"),
    ("shark", "shark"),
    ("bub", "fish"),
    ("puku", "fish"),
    ("fish", "fish"),
    ("gesso", "gesso"),
    ("blooper", "gesso"),
    ("monty", "mole"),
    ("mole", "mole"),
    ("spindrift", "hopper"),
    ("hopper", "hopper"),
    ("lava_bubble", "lava_bubble"),
    ("podobo", "lava_bubble"),
    ("amp", "amp"),
    ("wiggler", "wiggler"),
    ("hanachan", "wiggler"),
    ("telesa", "telesa"),
    ("boo", "ghost"),
    ("ghost", "ghost"),
    ("piano", "mimic"),
    ("mimic", "mimic"),
    ("mr_i", "eyeball"),
    ("eyeball", "eyeball"),
    ("manta", "manta"),
    ("penguin", "penguin"),
    ("urchin", "urchin"),
    ("karon", "karon"),
    ("kinoko", "punching_kinoko"),
    ("lakitu", "lakitu"),
    ("jugem", "lakitu"),
    ("kameck", "kameck"),
    ("homingkiller", "homing_killer"),
    ("magnumkiller", "magnum_killer"),
    ("spiny", "spiny"),
    ("togezo", "spiny"),
    ("koopa", "koopa"),
    ("nokonoko", "koopa"),
    ("bobomb", "bobomb"),
    ("bomhei", "bobomb"),
    ("boss", "boss"),
    ("goomba", "goomba"),
    ("kuribo", "goomba"),
)


def infer_behavior(enemy: dict) -> str:
    """Infer the best matching `actor_ai.rs` behavior name from an enemy dict."""
    src = enemy.get("source") or {}
    tokens = " ".join(
        str(v)
        for v in (
            src.get("class", ""),
            src.get("preset", ""),
            src.get("behavior", ""),
            src.get("name", ""),
            enemy.get("id", ""),
            enemy.get("kind", ""),
        )
        if v
    ).lower()
    for needle, behavior in _NAME_TO_BEHAVIOR:
        if needle in tokens:
            return behavior
    kind = str(enemy.get("kind", "goomba")).lower()
    return kind if kind in BEHAVIOR_SPECS else "goomba"


def attach_actor_ai(enemies: list[dict]) -> int:
    """Attach `galaxy_ai` to every enemy that does not already have a dedicated integrator."""
    attached = 0
    for enemy in enemies:
        if any(enemy.get(f) is not None for f in DEDICATED_FIELDS):
            continue
        behavior = infer_behavior(enemy)
        enemy["galaxy_ai"] = dict(BEHAVIOR_SPECS[behavior])
        attached += 1
    return attached
