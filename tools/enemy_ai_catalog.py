"""Shared cross-game enemy AI catalog mapping SM64, SM64DS, Sunshine, and Galaxy 1/2
enemy classes / macro presets / kinds onto the deterministic behaviors in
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
    "actor_ai",
)

# Default AI specs keyed by `src/sim/actor_ai.rs` behavior name
BEHAVIOR_SPECS: dict[str, dict] = {
    "goomba": {
        "behavior": "goomba",
        "speed": 3.2,
        "detect_radius": 14.0,
        "patrol_radius": 2.5,
        "turn_rate": 3.0,
        "stompable": True,
    },
    # Super Mario Galaxy's own Goomba, with the values that import_galaxy.py gives it.
    "kuribo": {
        "behavior": "kuribo",
        "speed": 3.9,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "koopa": {
        "behavior": "koopa",
        "speed": 3.6,
        "detect_radius": 14.0,
        "patrol_radius": 3.0,
        "turn_rate": 3.0,
        "stompable": True,
    },
    "bobomb": {
        "behavior": "bobomb",
        "speed": 3.5,
        "detect_radius": 14.0,
        "patrol_radius": 2.5,
        "turn_rate": 3.0,
        "stompable": True,
    },
    "spiny": {
        "behavior": "spiny",
        "speed": 2.4,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.5,
        "stompable": False,
    },
    "chuckya": {
        "behavior": "chuckya",
        "speed": 3.0,
        "detect_radius": 14.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.2,
        "stompable": False,
    },
    "whomp": {
        "behavior": "whomp",
        "speed": 2.6,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "thwomp": {
        "behavior": "thwomp",
        "speed": 3.5,
        "detect_radius": 12.0,
        "patrol_radius": 3.2,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "crusher": {
        "behavior": "crusher",
        "speed": 3.5,
        "detect_radius": 12.0,
        "patrol_radius": 3.2,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "piranha": {
        "behavior": "piranha",
        "speed": 3.2,
        "detect_radius": 10.0,
        "patrol_radius": 1.8,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "pokey": {
        "behavior": "pokey",
        "speed": 2.8,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "chomp": {
        "behavior": "chomp",
        "speed": 5.5,
        "detect_radius": 12.0,
        "patrol_radius": 4.0,
        "turn_rate": 3.0,
        "stompable": False,
    },
    "bully": {
        "behavior": "bully",
        "speed": 3.8,
        "detect_radius": 14.0,
        "patrol_radius": 3.0,
        "turn_rate": 2.5,
        "stompable": False,
    },
    "swoop": {
        "behavior": "swoop",
        "speed": 4.5,
        "detect_radius": 15.0,
        "patrol_radius": 2.5,
        "turn_rate": 3.0,
        "stompable": True,
    },
    "fly_guy": {
        "behavior": "fly_guy",
        "speed": 4.0,
        "detect_radius": 15.0,
        "patrol_radius": 3.0,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "skeeter": {
        "behavior": "skeeter",
        "speed": 4.2,
        "detect_radius": 14.0,
        "patrol_radius": 3.5,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "spider": {
        "behavior": "spider",
        "speed": 3.8,
        "detect_radius": 14.0,
        "patrol_radius": 2.2,
        "turn_rate": 3.0,
        "stompable": True,
    },
    "fish": {
        "behavior": "fish",
        "speed": 3.2,
        "detect_radius": 12.0,
        "patrol_radius": 3.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "shark": {
        "behavior": "shark",
        "speed": 4.0,
        "detect_radius": 16.0,
        "patrol_radius": 5.0,
        "turn_rate": 1.8,
        "stompable": False,
    },
    "eel": {
        "behavior": "eel",
        "speed": 3.5,
        "detect_radius": 14.0,
        "patrol_radius": 3.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "gesso": {
        "behavior": "gesso",
        "speed": 4.5,
        "detect_radius": 15.0,
        "patrol_radius": 3.5,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "mole": {
        "behavior": "mole",
        "speed": 3.0,
        "detect_radius": 12.0,
        "patrol_radius": 1.5,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "hopper": {
        "behavior": "hopper",
        "speed": 3.6,
        "detect_radius": 14.0,
        "patrol_radius": 2.0,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "rolling": {
        "behavior": "rolling",
        "speed": 5.0,
        "detect_radius": 12.0,
        "patrol_radius": 4.0,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "lava_bubble": {
        "behavior": "lava_bubble",
        "speed": 4.0,
        "detect_radius": 10.0,
        "patrol_radius": 3.0,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "amp": {
        "behavior": "amp",
        "speed": 3.2,
        "detect_radius": 10.0,
        "patrol_radius": 2.2,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "wiggler": {
        "behavior": "wiggler",
        "speed": 3.4,
        "detect_radius": 15.0,
        "patrol_radius": 3.0,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "ghost": {
        "behavior": "ghost",
        "speed": 3.2,
        "detect_radius": 16.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "mimic": {
        "behavior": "mimic",
        "speed": 4.0,
        "detect_radius": 9.0,
        "patrol_radius": 2.0,
        "turn_rate": 2.5,
        "stompable": False,
    },
    "boss": {
        "behavior": "boss",
        "speed": 3.8,
        "detect_radius": 20.0,
        "patrol_radius": 4.0,
        "turn_rate": 2.2,
        "stompable": False,
    },
    "turtle_boss": {
        "behavior": "turtle_boss",
        "speed": 4.2,
        "detect_radius": 22.0,
        "patrol_radius": 4.0,
        "turn_rate": 2.4,
        "stompable": False,
    },
    "king_bobomb": {
        "behavior": "king_bobomb",
        "speed": 3.4,
        "detect_radius": 18.0,
        "patrol_radius": 3.5,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "eyeball": {
        "behavior": "eyeball",
        "speed": 0.0,
        "detect_radius": 12.0,
        "patrol_radius": 0.0,
        "turn_rate": 3.0,
        "stompable": False,
    },
    "manta": {
        "behavior": "manta",
        "speed": 3.6,
        "detect_radius": 16.0,
        "patrol_radius": 4.0,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "penguin": {
        "behavior": "penguin",
        "speed": 3.0,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.5,
        "stompable": True,
    },
    "urchin": {
        "behavior": "urchin",
        "speed": 1.8,
        "detect_radius": 10.0,
        "patrol_radius": 1.8,
        "turn_rate": 1.0,
        "stompable": False,
    },
    "karon": {
        "behavior": "karon",
        "speed": 2.8,
        "detect_radius": 14.0,
        "patrol_radius": 3.0,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "punching_kinoko": {
        "behavior": "punching_kinoko",
        "speed": 3.0,
        "detect_radius": 12.0,
        "patrol_radius": 2.5,
        "turn_rate": 2.2,
        "stompable": True,
    },
    "lakitu": {
        "behavior": "lakitu",
        "speed": 4.0,
        "detect_radius": 18.0,
        "patrol_radius": 4.5,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "telesa": {
        "behavior": "telesa",
        "speed": 3.4,
        "detect_radius": 18.0,
        "patrol_radius": 0.0,
        "turn_rate": 2.0,
        "stompable": False,
    },
    "kameck": {
        "behavior": "kameck",
        "speed": 2.5,
        "detect_radius": 24.0,
        "patrol_radius": 3.0,
        "turn_rate": 2.0,
        "stompable": True,
    },
    "homing_killer": {
        "behavior": "homing_killer",
        "speed": 7.5,
        "detect_radius": 22.0,
        "patrol_radius": 0.0,
        "turn_rate": 1.6,
        "stompable": False,
    },
    "magnum_killer": {
        "behavior": "magnum_killer",
        "speed": 6.0,
        "detect_radius": 28.0,
        "patrol_radius": 0.0,
        "turn_rate": 0.6,
        "stompable": False,
    },
    "yumbo": {
        "behavior": "yumbo",
        "speed": 8,
        "detect_radius": 13,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": True,
    },
    "lamp_trap": {
        "behavior": "lamp_trap",
        "speed": 5,
        "detect_radius": 12,
        "patrol_radius": 9,
        "turn_rate": 3,
        "stompable": False,
    },
    "surf_geso": {
        "behavior": "surf_geso",
        "speed": 6,
        "detect_radius": 10,
        "patrol_radius": 5,
        "turn_rate": 3,
        "stompable": False,
    },
    "super_dreamer": {
        "behavior": "super_dreamer",
        "speed": 3,
        "detect_radius": 14,
        "patrol_radius": 3,
        "turn_rate": 3,
        "stompable": True,
    },
    "snowman": {
        "behavior": "snowman",
        "speed": 8,
        "detect_radius": 16,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": True,
    },
    "fire_spitter": {
        "behavior": "fire_spitter",
        "speed": 8,
        "detect_radius": 18,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": False,
    },
    "fire_plant": {
        "behavior": "fire_plant",
        "speed": 8,
        "detect_radius": 12,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": True,
    },
    "snufit": {
        "behavior": "snufit",
        "speed": 7,
        "detect_radius": 13,
        "patrol_radius": 2,
        "turn_rate": 3,
        "stompable": True,
    },
    "moneybag": {
        "behavior": "moneybag",
        "speed": 4,
        "detect_radius": 7,
        "patrol_radius": 4,
        "turn_rate": 3,
        "stompable": True,
    },
    "wind": {
        "behavior": "wind",
        "speed": 24,
        "detect_radius": 10,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": False,
    },
    "tornado": {
        "behavior": "tornado",
        "speed": 42,
        "detect_radius": 5,
        "patrol_radius": 4,
        "turn_rate": 3,
        "stompable": False,
    },
    "clam": {
        "behavior": "clam",
        "speed": 0,
        "detect_radius": 4,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": False,
    },
    "big_boo": {
        "behavior": "big_boo",
        "speed": 3.6,
        "detect_radius": 15,
        "patrol_radius": 2,
        "turn_rate": 3,
        "stompable": True,
    },
    "klepto": {
        "behavior": "klepto",
        "speed": 5,
        "detect_radius": 15,
        "patrol_radius": 6,
        "turn_rate": 3,
        "stompable": True,
    },
    "tox_box": {
        "behavior": "tox_box",
        "speed": 3,
        "detect_radius": 11,
        "patrol_radius": 4,
        "turn_rate": 3,
        "stompable": False,
    },
    "heave_ho": {
        "behavior": "heave_ho",
        "speed": 3,
        "detect_radius": 9,
        "patrol_radius": 3,
        "turn_rate": 3,
        "stompable": False,
    },
    "book": {
        "behavior": "book",
        "speed": 5,
        "detect_radius": 12,
        "patrol_radius": 0,
        "turn_rate": 3,
        "stompable": True,
    },
}

# Reference labels from SM64DSe-Ultimate/assets/objectdb.xml (see OBJECT_REFERENCE
# in import_sm64ds). Require the ROM actor ID too. Skip NPCs, scenery and managers.
DS_ACTORS = {
    10: (219, "WANWAN", "chomp"),
    13: (220, "IRON_BALL", "rolling"),
    14: (221, "GORO_ROCK", "rolling"),
    16: (201, "KURIBO_S", "goomba"),
    17: (202, "KURIBO_L", "goomba"),
    21: (203, "NOKONOKO", "koopa"),
    22: (204, "NOKONOKO_S", "koopa"),
    48: (337, "WANWAN2", "chomp"),
    56: (189, "BOMBKING", "king_bobomb"),
    57: (223, "SNOWMAN", "snowman"),
    58: (249, "PIANO", "mimic"),
    59: (250, "PAKUN", "piranha"),
    64: (164, "BATAN", "whomp"),
    65: (165, "BATANKING", "whomp"),
    67: (209, "TERESA", "ghost"),
    68: (210, "BOSS_TERESA", "big_boo"),
    85: (225, "SHARK", "shark"),
    143: (196, "LAVA", "lava_bubble"),
    146: (255, "SPIDER", "spider"),
    148: (265, "JUGEM", "lakitu"),
    149: (261, "GAMAGUCHI", "moneybag"),
    150: (262, "EYEKUN", "eyeball"),
    151: (263, "EYEKUN_BOSS", "eyeball"),
    152: (193, "BATTA_BLOCK", "hopper"),
    165: (275, "SNOWMAN_BREATH", "wind"),
    166: (227, "PUKUPUKU", "fish"),
    170: (230, "MENBO", "skeeter"),
    172: (231, "HYUHYU", "wind"),
    189: (232, "PROPELLER_HEYHO", "fly_guy"),
    234: (228, "BAKUBAKU", "shark"),
    240: (215, "DONKETU", "bully"),
    241: (216, "BOSS_DONKETU", "bully"),
    242: (309, "ONIMASU", "tox_box"),
    247: (236, "YUREI_MUCHO", "snufit"),
    248: (310, "CHOROPU", "mole"),
    250: (237, "BASABASA", "swoop"),
    252: (239, "JANGO", "klepto"),
    253: (240, "SANBO", "pokey"),
    259: (312, "HUWAHUWA", "hopper"),
    261: (242, "MORAY", "eel"),
    263: (315, "OBJ_SHELL", "clam"),
    266: (318, "OBJ_FLAMETHROWER", "fire_spitter"),
    287: (327, "KILLER_BOOK", "book"),
    290: (217, "ICE_DONKETU", "bully"),
    294: (326, "CHAIR", "mimic"),
    301: (190, "HOLHEI", "chuckya"),
    307: (214, "BUBBLE", "lava_bubble"),
    312: (251, "FIREPAKUN", "fire_plant"),
    313: (252, "FIREPAKUN_S", "fire_plant"),
    314: (253, "PAKUN2", "piranha"),
    320: (308, "TORNADO", "tornado"),
}

N64_ACTORS = {
    "bhvKoopa": "koopa",
    "bhvThwomp2": "thwomp",
    "bhvBulletBill": "magnum_killer",
    "macro_chain_chomp": "chomp",
    "macro_koopa": "koopa",
    "bhvKingBobomb": "king_bobomb",
    "bhvBoBBowlingBallSpawner": "rolling",
    "bhvTTMBowlingBallSpawner": "rolling",
    "bhvTHIBowlingBallSpawner": "rolling",
    "bhvPitBowlingBall": "rolling",
    "bhvWhompKingBoss": "whomp",
    "bhvSmallWhomp": "whomp",
    "macro_whomp": "whomp",
    "macro_piranha_plant": "piranha",
    "bhvPiranhaPlant": "piranha",
    "bhvUnagi": "eel",
    "macro_clam_shell": "clam",
    "bhvMrBlizzard": "snowman",
    "macro_mr_blizzard_1": "snowman",
    "bhvGhostHuntBigBoo": "big_boo",
    "bhvGhostHuntBoo": "ghost",
    "bhvBoo": "ghost",
    "bhvBalconyBigBoo": "big_boo",
    "bhvMadPiano": "mimic",
    "bhvHauntedChair": "mimic",
    "macro_haunted_chair_2": "mimic",
    "bhvFlyingBookend": "book",
    "bhvMrI": "eyeball",
    "macro_jumping_box": "hopper",
    "macro_scuttlebug_spawner": "spider",
    "macro_flamethrower": "fire_spitter",
    "bhvBigBully": "bully",
    "bhvBigBullyWithMinions": "bully",
    "bhvSmallBully": "bully",
    "bhvBouncingFireball": "lava_bubble",
    "bhvToxBox": "tox_box",
    "bhvTweester": "tornado",
    "bhvKlepto": "klepto",
    "macro_pokey_1": "pokey",
    "macro_fire_fly_guy": "fly_guy",
    "bhvSushiShark": "shark",
    "bhvBigChillBully": "bully",
    "macro_moneybag": "moneybag",
    "bhvSkeeter": "skeeter",
    "macro_heave_ho": "heave_ho",
    "bhvMontyMole": "mole",
    "bhvFirePiranhaPlant": "fire_plant",
    "bhvBubba": "shark",
    "macro_small_bully": "bully",
    "macro_fire_piranha_plant_1": "fire_plant",
    "macro_circling_amp": "amp",
    "macro_enemy_lakitu": "lakitu",
    "macro_fly_guy": "fly_guy",
    "macro_chuckya": "chuckya",
    "macro_fire_spitter": "fire_spitter",
    "bhvSLSnowmanWind": "wind",
    "bhvGoombaTripletSpawner": "goomba",
    "macro_goomba_triplet_spawner": "goomba",
}

SUNSHINE_ACTORS = {
    "Yumbo": "yumbo",
    "Amenbo": "skeeter",
    "StayPakkun": "piranha",
    "SamboFlower": "pokey",
    "PoiHana": "chuckya",
    "PoiHanaRed": "chuckya",
    "Puncher": "punching_kinoko",
    "FireWanwan": "chomp",
    "FireHamuKuri": "spiny",
    "ElecNokonoko": "spiny",
    "Gesso": "gesso",
    "LandGesso": "hopper",
    "MameGesso": "gesso",
    "Kazekun": "wind",
    "KBossPakkun": "boss",
    "BossDangoHamuKuri": "wiggler",
    "BossGesso": "boss",
    "BossManta": "manta",
    "LampTrap": "lamp_trap",
}

GALAXY_ACTORS = {
    "BasaBasa": "swoop",
    "MechanicKoopaMini": "spiny",
    "OnimasuPivot": "tox_box",
    "SearchBeamer": "fire_spitter",
    "TwisterSanSlim": "tornado",
    "PakkunPetit": "piranha",
    "PakkunFlower": "piranha",
    "Wanwan": "chomp",
    "Nokonoko": "koopa",
    "Togezo": "spiny",
    "Jugem": "lakitu",
    "Teresa": "telesa",
    "Gesso": "gesso",
    "SamboHead": "pokey",
    "Patakuri": "hopper",
}

# Substring patterns matched against enemy source class / preset / behavior / kind
_NAME_TO_BEHAVIOR: tuple[tuple[str, str], ...] = (
    ("king_bobomb", "king_bobomb"),
    ("kingbobomb", "king_bobomb"),
    ("koopavs", "turtle_boss"),
    ("bowser", "turtle_boss"),
    ("thwomp", "thwomp"),
    ("whomp", "whomp"),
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
    ("lava_bubble", "lava_bubble"),
    ("bub", "fish"),
    ("puku", "fish"),
    ("fish", "fish"),
    ("gesso", "gesso"),
    ("blooper", "gesso"),
    ("monty", "mole"),
    ("mole", "mole"),
    ("spindrift", "hopper"),
    ("hopper", "hopper"),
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
    for field in ("class", "behavior", "preset"):
        name = src.get(field)
        for catalog in (SUNSHINE_ACTORS, GALAXY_ACTORS, N64_ACTORS):
            if name in catalog:
                return catalog[name]
    tokens = " ".join(
        str(v)
        for v in (
            src.get("class", ""),
            src.get("preset", ""),
            src.get("behavior", ""),
            src.get("name", ""),
            src.get("internal_name", ""),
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


def reference_enemy(
    identifier, position, behavior, source, *, radius=0.55, boss=False, variants=None
):
    kind = (
        "boss" if boss else behavior if behavior in {"thwomp", "bobomb"} else "goomba"
    )
    return {
        "id": identifier,
        "kind": kind,
        "position": position,
        "radius": radius,
        "health": 3 if boss else 2 if behavior == "yumbo" else 1,
        "galaxy_ai": dict(BEHAVIOR_SPECS[behavior]),
        "variants": variants or [],
        "source": {**source, "fidelity": "decoded_placement_reference_ai"},
    }


def add_n64_actors(level):
    """Expand known unsupported placements without converting managers, NPCs or doors."""
    import re

    report = level["metadata"]["import_report"]
    records = report["mapped_objects"]
    sources = {row.get("entity_id"): row for row in records}
    # Importer star_XX names are ordinals, not necessarily original act IDs.
    acts = {}
    for number in range(1, 7):
        variant = f"actors_act_{number}"
        level["variants"].append(
            {"id": variant, "name": f"Actor inspection / Act {number}"}
        )
        acts[variant] = number
    for v in level["variants"]:
        args = sources.get(v.get("goal_star"), {}).get("args", [])
        match = re.search(r"STAR_INDEX_ACT_([1-6])\b", " ".join(args))
        if match:
            acts[v["id"]] = int(match[1])
    remaining = []
    added = 0
    for row in report["unsupported_records"]:
        name = row.get("behavior")
        behavior = N64_ACTORS.get(name)
        if name == "bhvKoopa" and "KOOPA_BP_NORMAL" not in " ".join(row["args"]):
            remaining.append(row)
            continue
        if not behavior or not row.get("position"):
            remaining.append(row)
            continue
        variants = []
        if row["macro"] == "OBJECT_WITH_ACTS":
            enabled = set(map(int, re.findall(r"\bACT_([1-6])\b", row["args"][-1])))
            if enabled:
                variants = [
                    v["id"]
                    for v in level["variants"]
                    if acts.get(v["id"], 1) in enabled
                ]
                if not variants:
                    remaining.append(row)
                    continue
        boss = name in {
            "bhvKingBobomb",
            "bhvWhompKingBoss",
            "bhvBigBully",
            "bhvBigBullyWithMinions",
            "bhvBigChillBully",
            "bhvGhostHuntBigBoo",
            "bhvBalconyBigBoo",
        }
        radius = 1.15 if boss else 0.55
        x, y, z = row["position"]
        ids = []
        for dx in ((-1.2, 0, 1.2) if "triplet" in name.lower() else (0,)):
            identifier = f"n64_actor_{len(level['enemies']):04d}"
            ids.append(identifier)
            level["enemies"].append(
                reference_enemy(
                    identifier,
                    [x + dx, y + radius, z],
                    behavior,
                    {"behavior": name, "line": row["line"]},
                    boss=boss,
                    radius=radius,
                    variants=variants,
                )
            )
            added += 1
        records.append(
            {
                **row,
                "entity_ids": ids,
                "reason": "Placement with reference AI and approximate home radius",
            }
        )
    report["unsupported_records"] = remaining
    report["reference_actor_count"] = added + attach_actor_ai(level["enemies"])
    level["description"] = (
        "Local N64 collision and actor placements with reference AI. Missing scripts are listed in the import report."
    )
    boss_practice(level)
    return added


def add_ds_actors(ds, parsed, scale, entities):
    """Only decode known pairs and preserve star filters and overlay provenance."""
    mapped = set()
    for table, sub, record, _, base in ds._records(parsed):
        spec = DS_ACTORS.get(base.get("object_id"))
        if not spec or spec[0] != base.get("actor_id") or "position" not in record:
            continue
        stars = ds._allowed(sub)
        if not stars:
            continue
        actor_id, name, behavior = spec
        boss = name in {
            "BOMBKING",
            "BATANKING",
            "BOSS_TERESA",
            "BOSS_DONKETU",
            "EYEKUN_BOSS",
            "ICE_DONKETU",
        }
        radius = (
            1.1
            if boss
            else 0.33 if name.endswith("_S") else 0.87 if name == "KURIBO_L" else 0.55
        )
        pos = ds._scaled_position(record["position"], scale)
        pos[1] += radius
        identifier = ds._entity_id(name.lower(), record, table, sub)
        enemy = reference_enemy(
            identifier,
            pos,
            behavior,
            {
                **ds._source(record, sub),
                "area": table["area"],
                "internal_name": name,
                "actor_id": actor_id,
                "object_id": base["object_id"],
            },
            boss=boss,
            radius=radius,
            variants=ds._variants_for(stars),
        )
        entities["enemies"].append(enemy)
        mapped.add(record["overlay_offset"])
    entities["unsupported"] = [
        r for r in entities["unsupported"] if r["overlay_offset"] not in mapped
    ]
    return len(mapped)


def boss_practice(level):
    """Keep encounter training separate from recorded stars and story progression."""
    for index, enemy in enumerate(level["enemies"]):
        if enemy["kind"] != "boss":
            continue
        ai = enemy.get("galaxy_ai", {})
        behavior = ai.get("behavior")
        if behavior not in {
            "big_boo",
            "whomp",
            "king_bobomb",
            "eyeball",
            "boss",
            "wiggler",
            "manta",
            "bully",
        }:
            continue
        if behavior == "bully":
            ai["stompable"] = True
        # Multi-area DS placements outside the collision map need a transition first.
        if enemy.get("source", {}).get("area") not in (None, 0):
            continue
        source = enemy.get("variants") or [level["default_variant"]]
        parent = next(v for v in level["variants"] if v["id"] == source[0])
        variant = f"practice_boss_{index}"
        goal = variant + "_finish"
        if any(v["id"] == variant for v in level["variants"]):
            continue
        # Carry over the parent's content mask and spawn, excluding its terminal goal.
        for group, items in level.items():
            if group == "variants" or not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and source[0] in item.get("variants", []):
                    item["variants"].append(variant)
        label = (
            enemy["source"].get("class")
            or enemy["source"].get("internal_name")
            or enemy["source"]["behavior"]
        )
        level["variants"].append(
            {
                **parent,
                "id": variant,
                "name": f"Practice / Defeat {label} ({index})",
                "goal_star": goal,
            }
        )
        level["collectibles"].append(
            {
                "id": goal,
                "kind": "finish",
                "position": enemy["position"],
                "radius": 1.3,
                "variants": [variant],
                "spawn": {
                    "trigger": "enemy_defeated",
                    "source": enemy["id"],
                    "at": "source",
                },
                "source": {
                    "fidelity": "authored_boss_practice",
                    "base_variant": source[0],
                },
            }
        )
