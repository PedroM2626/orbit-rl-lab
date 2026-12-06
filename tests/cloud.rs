use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;
fn world(lifetime: f32) -> CompiledLevel {
    let level:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"cloud","name":"Cloud Flower","physics_profile":"galaxy",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-20,-10,-20],"max":[20,40,20]},
        "cloud":{"lifetime":lifetime,"gravity_scale":1},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[30,1,30]}],
        "collectibles":[{"id":"flower","kind":"cloud_flower","position":[0,0.6,0],"respawn_steps":600}],
        "enemies":[{"id":"enemy","kind":"goomba","position":[5,0.6,0],"radius":0.6}]
    })).unwrap();
    CompiledLevel::new(level, "").unwrap()
}
#[test]
fn flower_grants_three_airborne_clouds_and_held_spin_does_not_repeat() {
    let c = world(20.);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert!(s.cloud_form);
    assert_eq!(s.cloud_charges, 3);
    for expected in (0..3).rev() {
        s.step(&c, &[0., 0., 1., 0., 0.]);
        s.step(&c, &[0., 0., 0., 0., 1.]);
        assert_eq!(s.cloud_charges, expected);
        let count = s.cloud_platforms.len();
        for _ in 0..20 {
            s.step(&c, &[0., 0., 0., 0., 1.]);
        }
        assert_eq!(s.cloud_platforms.len(), count);
    }
    assert_eq!(s.cloud_platforms.len(), 3);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert_eq!(s.cloud_platforms.len(), 3);
    assert_eq!(s.stars, 0);
    assert!(!s.done());
}
#[test]
fn clouds_expire_and_damage_removes_transformation() {
    let c = world(0.2);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert_eq!(s.cloud_platforms.len(), 1);
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.cloud_platforms.is_empty());
    s.position = Vec3::new(5.7, 0.45, 0.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; 5]);
    assert_eq!(s.health, 6);
    assert!(!s.cloud_form);
    assert_eq!(s.cloud_charges, 0);
}

#[test]
fn measured_cloud_fades_with_a_fixed_top_and_expires() {
    let mut level = serde_json::to_value(world(394.0 / 60.0).level).unwrap();
    level["cloud"]["fade_seconds"] = json!(62.0 / 60.0);
    level["cloud"]["size"] = json!([5.0, 1.8, 5.0]);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    let cloud = &s.cloud_platforms[0];
    let top = cloud.position.y + cloud.size.y * 0.5;
    for _ in 0..180 {
        s.step(&c, &[0.; 5]);
    }
    let cloud = &s.cloud_platforms[0];
    assert!(cloud.size.x < 5.0 && cloud.size.x > 0.5);
    assert!((cloud.position.y + cloud.size.y * 0.5 - top).abs() < 0.0001);
    for _ in 0..17 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.cloud_platforms.is_empty());
}

#[test]
fn measured_cloud_launch_rises_before_it_can_support_mario() {
    let mut level = serde_json::to_value(world(394.0 / 60.0).level).unwrap();
    level["cloud"]["measured_spawn"] = json!(true);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 1., 0., 1.]);
    assert!(!s.grounded);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    let spawn_height = s.cloud_platforms[0].position.y;
    for _ in 0..15 {
        s.step(&c, &[0.; 5]);
    }
    assert!((s.cloud_platforms[0].position.y - spawn_height - 1.6).abs() < 0.06);
}

#[test]
fn cloud_descent_uses_its_measured_gravity() {
    let mut level = serde_json::to_value(world(6.0).level).unwrap();
    level["cloud"]["fall_gravity_scale"] = json!(16.2 / 28.0);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut state = State::new(&c, 0);
    state.step(&c, &[0.; 5]);
    assert!(state.cloud_form);
    state.position.y = 10.0;
    state.grounded = false;
    state.velocity.y = -1.0;
    state.step(&c, &[0.; 5]);
    let gravity = (-1.0 - state.velocity.y) / mario_rl::sim::CONTROL_DT;
    assert!((gravity - 16.2).abs() < 0.01, "observed {gravity} m/s²");
}

#[test]
fn stationary_cloud_jumps_match_the_tap_and_hold_peaks() {
    let mut level = serde_json::to_value(world(6.0).level).unwrap();
    level["cloud"]["gravity_scale"] = json!(0.65);
    level["cloud"]["fall_gravity_scale"] = json!(16.2 / 28.0);
    level["cloud"]["stationary_jump"] = json!({
        "launch_speed": 14.4, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2.0,
    });
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    for (hold, expected_peak) in [(1, 1.953), (40, 3.321)] {
        let mut state = State::new(&c, 0);
        for _ in 0..30 {
            state.step(&c, &[0.; 5]);
        }
        let start = state.position.y;
        let mut peak = 0.0_f32;
        for control in 0..40 {
            state.step(&c, &[0., 0., f32::from(control < hold), 0., 0.]);
            peak = peak.max(state.position.y - start);
        }
        assert!((peak - expected_peak).abs() < 0.05, "observed {peak} m");
    }
}

#[test]
fn water_cancels_cloud_mario_even_when_a_flower_is_collected_in_it() {
    let mut level = serde_json::to_value(world(10.).level).unwrap();
    level["water"] = json!([{"id":"pool","depth":5,"vertices":[[-10,2,-10],[10,2,-10],[10,2,10],[-10,2,10]],"triangles":[[0,1,2],[0,2,3]]}]);
    let c = CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert!(s.in_water);
    assert!(!s.cloud_form);
    assert_eq!(s.cloud_charges, 0);
}

#[test]
fn a_flower_regenerates_and_refills_spent_charges() {
    let c = world(10.);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    s.position = Vec3::new(3., 0.45, 0.);
    s.cloud_charges = 0;
    for _ in 0..601 {
        s.step(&c, &[0.; 5]);
    }
    assert!(!s.collected[0]);
    s.position = Vec3::new(0., 0.45, 0.);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.cloud_charges, 3);
}
