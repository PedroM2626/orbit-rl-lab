use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn level() -> Value {
    json!({"schema_version":1,"id":"ds_interactions","name":"DS interactions",
        "physics_profile":"mario64_ds","spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-40,-30,-40],"max":[40,40,40]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[70,1,70]}]})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value(v).unwrap(), "").unwrap()
}

#[test]
fn a_step_switch_activates_from_standing_and_a_pound_switch_still_requires_the_attack() {
    for kind in ["step", "ground_pound"] {
        let mut v = level();
        v["switches"] = json!([{"id":"button","kind":kind,"position":[0,0,0],"radius":1.0}]);
        v["collectibles"] = json!([{"id":"coin","kind":"coin","position":[10,1,0],
            "spawn":{"trigger":"switch","source":"button","at":"authored"}}]);
        let c = compile(v);
        let mut s = State::new(&c, 0);
        s.step(&c, &[0.; 5]);
        assert_eq!(s.activated_switches[0], kind == "step");
        assert_eq!(s.collectible_spawned[0], kind == "step");
        let mut clone = s.clone();
        for _ in 0..30 {
            s.step(&c, &[0.; 5]);
            clone.step(&c, &[0.; 5]);
        }
        assert_eq!(s.json(&c), clone.json(&c));
    }
}

#[test]
fn ds_heart_heals_on_entry_then_every_ninety_frames_and_restores_its_cooldown() {
    let mut v = level();
    v["hearts"] = json!([{"id":"heart","position":[0,0.6,0],"radius":0.6,"kind":"ds"}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.health = 2;
    s.step(&c, &[0.; 5]);
    assert_eq!(s.health, 3);
    for _ in 0..80 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.health, 3);
    let mut clone = s.clone();
    for _ in 0..11 {
        s.step(&c, &[0.; 5]);
        clone.step(&c, &[0.; 5]);
    }
    assert_eq!(s.health, 4);
    assert_eq!(s.json(&c), clone.json(&c));
    s.position.x = 10.;
    s.step(&c, &[0.; 5]);
    s.position.x = 0.;
    s.step(&c, &[0.; 5]);
    assert_eq!(s.health, 5);
    let mut fast = State::new(&c, 0);
    fast.health = 2;
    fast.velocity = Vec3::new(12., 0., 0.);
    fast.step(&c, &[0.; 5]);
    assert!(fast.health > 3);
}

#[test]
fn the_original_ds_death_plane_terminates_a_fall_instead_of_becoming_a_safe_floor() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/ttc_ds_original.json");
    if !path.exists() {
        return;
    }
    let c = CompiledLevel::new(Level::load(path).unwrap(), "star_3_stopped").unwrap();
    assert_eq!(
        c.level.meshes[0]
            .surfaces
            .iter()
            .filter(|s| s.contains("DEATH"))
            .count(),
        2
    );
    assert_eq!(c.level.poles.len(), 2);
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(0., -79., 0.);
    s.velocity = Vec3::new(0., -4., 0.);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
        if s.done() {
            break;
        }
    }
    assert!(s.terminated && !s.success);
}
