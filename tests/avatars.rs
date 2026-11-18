use mario_rl::{
    avatar::{Character, PowerUp},
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn world(profile: &str, character: &str, extra: Value) -> CompiledLevel {
    let mut v = json!({"schema_version":1,"id":"avatars","name":"Avatar test","physics_profile":profile,
        "character":character,"spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-40,-50],"max":[50,80,50]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[80,1,80]}],"max_steps":1200});
    v.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}
fn flower() -> Value {
    json!({"collectibles":[{"id":"flower","kind":"power_flower","position":[0,0.45,0]}]})
}

#[test]
fn ds_flower_resolves_to_the_current_character_without_becoming_a_star() {
    for (name, power) in [
        ("mario", PowerUp::Balloon),
        ("luigi", PowerUp::Vanish),
        ("wario", PowerUp::Metal),
        ("yoshi", PowerUp::Fire),
    ] {
        let c = world("mario64_ds", name, flower());
        let mut s = State::new(&c, 0);
        s.step(&c, &[0.; 5]);
        assert_eq!(s.avatar.power, power);
        assert_eq!(s.stars, 0);
        assert!(!s.success);
        assert!((s.avatar.seconds_left - 20.0).abs() < 0.01);
    }
}
#[test]
fn ds_caps_change_controls_and_damage_returns_to_the_base_character() {
    let c = world(
        "mario64_ds",
        "yoshi",
        json!({"collectibles":[{"id":"cap","kind":"cap_luigi","position":[0,0.45,0]}],
        "enemies":[{"id":"enemy","kind":"goomba","position":[3,0.45,0],"radius":0.6}]}),
    );
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.avatar.character, Character::Luigi);
    for _ in 0..20 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(s.health < 8);
    assert_eq!(s.avatar.character, Character::Yoshi);
}
#[test]
fn ds_source_ratios_and_galaxy_luigi_change_jump_or_traction() {
    for profile in ["mario64_ds", "galaxy"] {
        let a = world(profile, "mario", json!({}));
        let b = world(profile, "luigi", json!({}));
        let mut mario = State::new(&a, 0);
        let mut luigi = State::new(&b, 0);
        mario.step(&a, &[0.; 5]);
        luigi.step(&b, &[0.; 5]);
        mario.step(&a, &[0., 0., 1., 1., 0.]);
        luigi.step(&b, &[0., 0., 1., 1., 0.]);
        assert!(luigi.velocity.y > mario.velocity.y);
    }
    let p = mario_rl::level::PlayerPhysics::default();
    assert!(Character::Wario.physics("mario64_ds", p).jump_speeds[0] < p.jump_speeds[0]);
    assert!(Character::Yoshi.physics("mario64_ds", p).run_speed < p.run_speed);
}
#[test]
fn timed_power_expires_but_a_permanent_config_does_not() {
    for duration in [0.0, 0.1] {
        let c = world(
            "galaxy",
            "luigi",
            json!({"powerups":{"durations":{"fire":duration}},
            "collectibles":[{"id":"fire","kind":"fire_flower","position":[0,0.45,0]}]}),
        );
        let mut s = State::new(&c, 0);
        for _ in 0..6 {
            s.step(&c, &[0.; 5]);
        }
        assert_eq!(
            s.avatar.power,
            if duration == 0.0 {
                PowerUp::Fire
            } else {
                PowerUp::None
            }
        );
    }
}
#[test]
fn fire_projectile_hits_an_enemy_and_input_must_be_released_to_fire_again() {
    let c = world(
        "galaxy",
        "mario",
        json!({"collectibles":[{"id":"fire","kind":"fire_flower","position":[0,0.45,0]}],
        "enemies":[{"id":"enemy","kind":"goomba","position":[0,0.45,4],"radius":0.6}]}),
    );
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    for _ in 0..12 {
        s.step(&c, &[0., 0., 0., 0., 1.]);
    }
    assert_eq!(s.enemy_kills, 1);
    assert!(s.avatar.projectiles.is_empty());
    assert_eq!(s.stars, 0);
}
#[test]
fn ds_yoshi_flutter_is_bounded_and_caps_are_restricted_to_ds() {
    let c = world("mario64_ds", "yoshi", json!({}));
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    for _ in 0..100 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
    }
    assert_eq!(s.avatar.flutter_left, 0.0);
    assert!(s.position.y < 1.0);
    let mut invalid = c.level.clone();
    invalid.physics_profile = "galaxy".into();
    assert!(invalid.validate().is_err());
}
#[test]
fn snapshots_clone_power_clocks_and_projectiles_exactly() {
    let c = world(
        "galaxy",
        "luigi",
        json!({"collectibles":[{"id":"fire","kind":"fire_flower","position":[0,0.45,0]}]}),
    );
    let mut a = State::new(&c, 0);
    a.step(&c, &[0.; 5]);
    a.step(&c, &[0., 0., 0., 0., 1.]);
    let mut b = a.clone();
    for _ in 0..20 {
        a.step(&c, &[0.2, 0., 0., 0., 0.]);
        b.step(&c, &[0.2, 0., 0., 0., 0.]);
    }
    assert_eq!(a.json(&c), b.json(&c));
}

#[test]
fn metal_blocks_damage_but_void_death_still_ends_the_episode() {
    let mut spec = flower();
    spec["enemies"] = json!([{"id":"enemy","kind":"goomba","position":[0,0.45,3],"radius":0.6}]);
    let c = world("mario64_ds", "wario", spec);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    for _ in 0..20 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
    }
    assert_eq!(s.health, 8);
    assert_eq!(s.enemy_kills, 1);
    s.position = glam::Vec3::new(60.0, 0.45, 0.0);
    s.step(&c, &[0.; 5]);
    assert!(s.terminated);
    assert!(!s.success);
}
#[test]
fn each_form_collects_as_a_power_and_flight_does_not_need_world_y_gravity() {
    for kind in [
        "fire_flower",
        "bee_mushroom",
        "boo_mushroom",
        "spring_mushroom",
        "ice_flower",
        "rainbow_star",
        "red_star",
        "rock_mushroom",
        "spin_drill",
    ] {
        let c = world(
            "galaxy",
            "luigi",
            json!({"collectibles":[{"id":"item","kind":kind,"position":[0,0.45,0]}]}),
        );
        let mut s = State::new(&c, 0);
        s.step(&c, &[0.; 5]);
        assert_ne!(s.avatar.power, PowerUp::None, "{kind}");
        assert_eq!(s.stars, 0);
    }
    let mut spec = flower();
    spec["gravity"] = json!({"vector":[-28,0,0]});
    let c = world("mario64_ds", "mario", spec);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    let before = s.position;
    for _ in 0..15 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
    }
    assert!((s.position - before).dot(s.up) > 1.0);
}
#[test]
fn vanish_ignores_only_tagged_walls_and_wings_stack_with_metal() {
    let make = |kind: &str| {
        world(
            "mario64",
            "mario",
            json!({"collectibles":[
        {"id":"wing","kind":"wing_cap","position":[0,0.45,0]},
        {"id":"metal","kind":"metal_cap","position":[0,0.45,0]},
        {"id":"vanish","kind":"vanish_cap","position":[0,0.45,0]}],
        "meshes":[{"id":"wall","vertices":[[-8,-3,2],[8,-3,2],[8,8,2],[-8,8,2]],
        "triangles":[[0,1,2],[0,2,3]],"surfaces":[kind,kind]}]}),
        )
    };
    for (label, passes) in [
        ("SURFACE_VANISH_CAP_WALLS", true),
        ("SURFACE_DEFAULT", false),
    ] {
        let c = make(label);
        let mut s = State::new(&c, 0);
        s.step(&c, &[0.; 5]);
        assert!(s.avatar.wing_seconds > 0.0 && s.avatar.metal() && s.avatar.vanish());
        for _ in 0..30 {
            s.step(&c, &[0., 1., 0., 0., 0.]);
        }
        assert_eq!(s.position.z > 2.0, passes, "{label}: {}", s.position.z);
    }
}

#[test]
fn rainbow_protects_against_spikes_but_not_kill_volumes() {
    for (kind, dies) in [("spike", false), ("kill", true)] {
        let c = world(
            "galaxy",
            "mario",
            json!({"collectibles":[{"id":"power","kind":"rainbow_star","position":[0,0.45,0]}],
            "hazards":[{"id":"hazard","kind":kind,"position":[0,0.5,3],"size":[4,2,1]}]}),
        );
        let mut s = State::new(&c, 0);
        s.step(&c, &[0.; 5]);
        for _ in 0..20 {
            s.step(&c, &[0., 1., 0., 0., 0.]);
        }
        assert_eq!(s.terminated, dies, "{kind}");
    }
}

#[test]
fn mega_collects_ground_coins_with_its_expanded_body_and_feathers_replace_ds_forms() {
    let c = world(
        "mario64_ds",
        "mario",
        json!({"collectibles":[
        {"id":"mega","kind":"mega_mushroom","position":[0,0.45,0]},
        {"id":"coin","kind":"coin","position":[0,0.2,0.8],"radius":0.3}]}),
    );
    let mut s = State::new(&c, 0);
    for _ in 0..3 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.coins, 1);
    let c = world(
        "mario64_ds",
        "mario",
        json!({"collectibles":[
        {"id":"flower","kind":"power_flower","position":[0,0.45,0]},
        {"id":"feather","kind":"feather_flower","position":[0,0.45,0]}]}),
    );
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert!(s.avatar.wing_seconds > 0.0);
    assert_eq!(s.avatar.power, PowerUp::None);
}
