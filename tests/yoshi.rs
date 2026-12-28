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

fn target_course(wall: bool, fruit: bool) -> CompiledLevel {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["measured_tongue"] = json!(true);
    level["enemies"][0]["position"] = json!([0, 0.5, 2.9]);
    if fruit {
        level["collectibles"].as_array_mut().unwrap().push(json!({
            "id":"pepper", "kind":"dash_pepper", "position":[0,0.5,1.7], "radius":0.25
        }));
    }
    if wall {
        level["platforms"].as_array_mut().unwrap().push(json!({
            "id":"gate", "position":[0,1.8,1.15], "size":[6,4,0.1],
            "motion":{"kind":"ping_pong","axis":[1,0,0],"amplitude":0.1,"speed":1}
        }));
    }
    CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap()
}

fn shoot(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    let press = [0., 0., 0., 0., 1.];
    s.step(c, &press);
    s.step(c, &[0.; 5]);
    s.step(c, &press);
    assert_eq!(s.enemy_kills, 0);
    for _ in 0..3 {
        s.step(c, &[0.; 5]);
    }
    s
}

#[test]
fn tongue_hits_once_and_respects_a_moving_gate() {
    let c = target_course(false, false);
    let s = shoot(&c);
    assert_eq!(s.enemy_kills, 1);
    assert!(s.json(&c)["enemy_positions"]["enemy"].is_null());
    let blocked = target_course(true, true);
    let s = shoot(&blocked);
    assert_eq!(s.enemy_kills, 0);
    assert!(!s.collected[1]);
    assert!(s.json(&blocked)["enemy_positions"]["enemy"].is_array());
}

#[test]
fn pepper_is_nearest_target_and_expires_on_dismount() {
    use mario_rl::avatar::PowerUp;
    let c = target_course(false, true);
    let mut s = shoot(&c);
    assert_eq!(s.enemy_kills, 0);
    assert_eq!(s.avatar.power, PowerUp::Dash);
    s.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(!s.riding_yoshi);
    assert_eq!(s.avatar.power, PowerUp::None);
}

#[test]
fn source_laws_flutter_matches_double_time_capture_and_generalizes_to_ledge_fall() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["source_laws"] = json!(true);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    // Must reproduce the exact Dolphin Double Time captures via the closed-form SB4E01 equation.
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
        assert!(
            (peak - expected).abs() < 0.15,
            "source_laws {hold} controls: {peak} m (expected {expected})"
        );
        assert!(s.grounded && s.riding_yoshi);
    }

    // Walking off a ledge (without jumping) can still trigger closed-form flutter midair.
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.riding_yoshi);
    s.position = Vec3::new(0.0, 12.0, 0.0);
    s.velocity = Vec3::new(0.0, -3.0, 0.0);
    s.grounded = false;
    let mut saw_flutter = false;
    let mut climbed = false;
    for _ in 0..35 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
        saw_flutter |= s.yoshi_flutter_left > 0.0;
        climbed |= s.velocity.y > 4.0;
    }
    assert!(saw_flutter && climbed, "expected ledge-fall flutter lift");
}

#[test]
fn source_laws_caps_yoshi_combo_at_two_jumps_never_triple() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["source_laws"] = json!(true);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.riding_yoshi);
    for _ in 0..4 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded);
    let mut peaks = Vec::new();
    for _ in 0..3 {
        let start_y = s.position.y;
        let mut peak = 0.0_f32;
        s.step(&c, &[0., 0., 1., 0., 0.]);
        for _ in 0..60 {
            s.step(&c, &[0.; 5]);
            peak = peak.max(s.position.y - start_y);
            if s.grounded {
                break;
            }
        }
        peaks.push(peak);
    }
    // Single jump (22 u/f) < double jump (26 u/f), and third jump wraps back to single (never triple).
    assert!(
        peaks[1] > peaks[0] + 0.35,
        "double jump should exceed single: {peaks:?}"
    );
    assert!(
        (peaks[2] - peaks[0]).abs() < 0.05,
        "third jump must wrap to single (2-jump cap): {peaks:?}"
    );
}

#[test]
fn source_laws_applies_yoshi_walk_speed_and_dash_pepper_1_8x() {
    use mario_rl::avatar::PowerUp;
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["source_laws"] = json!(true);
    level["platforms"][0]["size"] = json!([200, 1, 200]);
    level["enemies"] = json!([]);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.riding_yoshi);
    for _ in 0..4 {
        s.step(&c, &[0.; 5]);
    }
    for _ in 0..45 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let yoshi_speed = s.velocity.x;
    assert!(
        (yoshi_speed - 10.8).abs() < 0.2,
        "expected MarioConstTable[2] 10.8 m/s walk speed, got {yoshi_speed}"
    );
    // Activate Dash Pepper -> 1.8 * 10.8 = 19.44 m/s.
    s.avatar.power = PowerUp::Dash;
    s.avatar.seconds_left = 10.0;
    for _ in 0..45 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let dash_speed = s.velocity.x;
    assert!(
        (dash_speed - 19.44).abs() < 0.35,
        "expected Dash Pepper 19.44 m/s (1.8x), got {dash_speed}"
    );
}

#[test]
fn source_laws_midair_dismount_launches_mario_up_15_6_and_forward_2_1() {
    let mut level = serde_json::to_value(course().level).unwrap();
    level["yoshi"]["source_laws"] = json!(true);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.riding_yoshi);
    s.position = Vec3::new(0.0, 5.0, 0.0);
    s.velocity = Vec3::ZERO;
    s.facing = Vec3::X;
    s.grounded = false;
    // Crouch + jump midair -> dismount boost (26 u/f = 15.6 m/s up, 3.5 u/f = 2.1 m/s lateral).
    s.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(!s.riding_yoshi);
    assert!(
        s.velocity.y > 14.0 && s.velocity.x > 1.8,
        "expected midair dismount boost (~15.6 up, ~2.1 fwd), got {}",
        s.velocity
    );
}

#[test]
fn follow_camera_stays_on_the_player_side_of_a_moving_gate() {
    let c = target_course(true, false);
    let mut s = State::new(&c, 0);
    s.facing = -Vec3::Z;
    let view = &s.json(&c)["chase_camera"];
    assert_eq!(view["blocked"], true);
    assert!(view["eye"][2].as_f64().unwrap() < 1.1);
    assert!((view["ground_distance"].as_f64().unwrap() - 0.45).abs() < 0.001);
}

#[test]
fn eased_lift_preserves_rail_timing_in_both_directions() {
    let mut m: mario_rl::level::Motion = serde_json::from_value(json!({
        "kind":"ping_pong","axis":[0,1,0],"speed":0,"path":[[0,0,0],[0,4,0]],
        "path_speed":1,"path_ease":true
    }))
    .unwrap();
    m.prepare();
    for (t, y) in [
        (0., 0.),
        (1., 0.625),
        (2., 2.),
        (4., 4.),
        (7., 0.625),
        (8., 0.),
    ] {
        assert_eq!(m.path_position(Vec3::ZERO, t).y, y);
    }
}
