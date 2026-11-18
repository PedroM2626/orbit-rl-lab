use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

fn course() -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version":1,"id":"yoshi","name":"Reference flutter",
        "physics_profile":"galaxy","spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-30,-30,-30],"max":[30,40,30]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[40,1,40]}],
        "yoshi":{"flutter_seconds":0.8,"flutter_speed":1.5},
        "collectibles":[{"id":"egg","kind":"yoshi_egg","position":[0,0.5,0]}],
        "enemies":[{"id":"enemy","kind":"goomba","position":[10,0.5,0]}]
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn egg_needs_spin_flutter_is_bounded_and_dismount_does_not_immediately_remount() {
    let c = course();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert!(!s.riding_yoshi);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.riding_yoshi);
    for _ in 0..8 {
        s.step(&c, &[0.; 5]);
    }
    let mut fluttered = false;
    for _ in 0..50 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
        fluttered |= s.yoshi_flutter_left > 0.0;
    }
    assert!(fluttered);
    assert_eq!(s.yoshi_flutter_left, 0.0);
    s.step(&c, &[0.; 5]);
    s.step(&c, &[0., 0., 1., 1., 1.]);
    assert!(!s.riding_yoshi);
    assert!(!s.collected[0]);
}

#[test]
fn damage_dismounts_and_a_snapshot_clone_preserves_flutter() {
    let c = course();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    s.position = Vec3::new(10.5, 0.45, 0.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; 5]);
    assert!(!s.riding_yoshi);
    assert_eq!(s.health, 8);
    let mut copy = s.clone();
    for _ in 0..20 {
        assert_eq!(s.step(&c, &[0.; 5]), copy.step(&c, &[0.; 5]));
    }
    assert_eq!(s.json(&c), copy.json(&c));
}
