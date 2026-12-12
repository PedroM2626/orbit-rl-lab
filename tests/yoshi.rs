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

#[test]
fn sampled_yoshi_jump_and_flutter_match_the_mounted_double_time_capture() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["measured_flutter"] = json!(true);
    level["yoshi"]["flutter_seconds"] = json!(1.0);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    for (hold, repress, expected) in [(1, false, 1.564), (55, false, 5.935), (1, true, 3.624)] {
        let mut s = State::new(&c, 0);
        s.step(&c, &[0., 0., 0., 0., 1.]);
        assert!(s.riding_yoshi);
        for _ in 0..4 {
            s.step(&c, &[0.; 5]);
        }
        let start_y = s.position.y;
        let mut peak = 0.0_f32;
        for frame in 0..90 {
            let pressed = frame < hold || (repress && (9..54).contains(&frame));
            s.step(&c, &[0., 0., f32::from(pressed), 0., 0.]);
            peak = peak.max(s.position.y - start_y);
        }
        assert!((peak - expected).abs() < 0.15, "{hold} controls: {peak} m");
        assert!(s.grounded && s.riding_yoshi);
    }
}

#[test]
fn sampled_yoshi_tongue_follows_the_empty_shot_timing() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["measured_tongue"] = json!(true);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut state = State::new(&c, 0);
    let neutral = [0.; 5];
    let tongue = [0., 0., 0., 0., 1.];
    state.step(&c, &tongue);
    assert!(state.riding_yoshi);
    state.step(&c, &neutral);
    let phases = [
        "windup", "extend", "extend", "extend", "retract", "retract", "retract", "retract",
        "retract", "retract",
    ];
    for phase in phases {
        state.step(&c, &tongue);
        assert_eq!(state.json(&c)["yoshi_tongue_phase"], phase);
    }
    for _ in 0..5 {
        state.step(&c, &tongue);
        assert!(state.json(&c)["yoshi_tongue_phase"].is_null());
    }
    state.step(&c, &neutral);
    state.step(&c, &tongue);
    assert_eq!(state.json(&c)["yoshi_tongue_phase"], "windup");
    state.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(!state.riding_yoshi);
    assert!(state.json(&c)["yoshi_tongue_phase"].is_null());
}

#[test]
fn the_reference_escape_moves_yoshi_and_restores_the_egg_after_timeout() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["panic"] = json!({"seconds": 1.5, "speed": 3.2});
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut state = State::new(&c, 0);
    state.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(state.riding_yoshi);
    state.position = Vec3::new(10.5, 0.45, 0.0);
    state.velocity = Vec3::ZERO;
    state.step(&c, &[0.; 5]);
    assert!(!state.riding_yoshi);
    assert_eq!(state.health, 8);
    assert_eq!(state.json(&c)["yoshi_fleeing"], true);
    let escape_start = state.collectible_positions[0];
    state.position = Vec3::new(0.0, 0.45, 0.0);
    state.velocity = Vec3::ZERO;
    for _ in 0..10 {
        state.step(&c, &[0.; 5]);
    }
    assert!(state.collectible_positions[0].x > escape_start.x + 0.8);
    for _ in 0..50 {
        state.step(&c, &[0.; 5]);
    }
    assert_eq!(state.json(&c)["yoshi_fleeing"], false);
    assert_eq!(
        state.collectible_positions[0],
        c.level.collectibles[0].position
    );
}
