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

fn source_cloud_world() -> CompiledLevel {
    let level: Level = serde_json::from_str(
        r#"{
        "schema_version": 1,
        "id": "cloud_source",
        "name": "SB4E01 Cloud Mario",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.55, 0.0], "yaw": 3.14159265},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0], "retain_direction": true},
        "bounds": {"min": [-100.0, -40.0, -100.0], "max": [100.0, 60.0, 100.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [100.0, 1.0, 100.0]}],
        "collectibles": [{"id": "flower", "kind": "cloud_flower", "position": [0.0, 0.55, 0.0], "radius": 0.75, "respawn_steps": 600}],
        "cloud": {
            "source_laws": true,
            "change_controls": 32,
            "stationary_jump": {"launch_speed": 14.4, "gravity_scale": 1.157142857142857, "release_multiplier": 2.0}
        },
        "player_physics": {
            "air_gravity_scale": 1.157142857142857,
            "terminal_speed": 21.0,
            "combo_from_landing": true,
            "combo_seconds": 0.12,
            "backflip_speed": 19.605,
            "backflip_horizontal": 3.0,
            "long_jump_speed": 9.21,
            "long_jump_forward": 9.9,
            "long_jump_gravity_scale": 0.6107142857142858,
            "long_jump_preserve_speed": true,
            "galaxy_shake": true,
            "galaxy_jump": {"landing_stick": 0.9},
            "galaxy_air": {"acceleration": [0.0665, 0.0775], "lean": [1.08, 1.16], "coast": 3, "frame_law": {}},
            "galaxy_foot": {"wall_radius": 0.6, "step_down": 0.15, "stance": {"level": true}},
            "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 1.157142857142857, "release_multiplier": 2.0},
            "double_jump_response": {"launch_speed": 15.6, "gravity_scale": 1.157142857142857, "release_multiplier": 2.0},
            "air_spin_response": {"lift_speed": 7.05, "step": 0.3, "lift_controls": 11, "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.032},
            "ground_response": {
                "start_speed": 0.0,
                "drive": 21.0,
                "drag": 2.6,
                "top_speed": 7.8,
                "coast_deceleration": 9.0,
                "brake_deceleration": 36.0,
                "brake_threshold": 4.8,
                "turn_speed": 6.0,
                "galaxy_walk": {
                    "top": 7.8,
                    "slow_start_frames": 10,
                    "inertia_stop": 0.94,
                    "inertia_max": 0.9,
                    "inertia_start": 0.95,
                    "inertia_release": 0.5,
                    "inertia_after_jump": 0.8,
                    "inertia_over_speed": 0.8,
                    "after_jump_frames": 30,
                    "targets": [0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
                    "raise": [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
                    "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98],
                    "stick_delay_frames": 1,
                    "inertia_crouch": 0.95,
                    "turn": {"inertia_slip": 0.86}
                }
            }
        }
    }"#,
    )
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn source_cloud_ground_spin_lifts_mario_and_bounces_on_spring() {
    let c = source_cloud_world();
    let mut s = State::new(&c, 0);
    for _ in 0..50 {
        s.step(&c, &[0.0; 5]);
    }
    assert!(s.cloud_form && s.grounded && s.cloud_charges == 3);
    let y0 = s.position.y;
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    let mut peak = 0.0_f32;
    for _ in 0..60 {
        s.step(&c, &[0.0; 5]);
        peak = peak.max(s.position.y - y0);
    }
    assert_eq!(s.cloud_charges, 2);
    assert_eq!(s.cloud_platforms.len(), 1);
    assert!(s.grounded);
    // Live Dolphin SB4E01 ground_spin peak is 1.75 m (1.60 m rise + spring overshoot).
    assert!(
        (peak - 1.78).abs() < 0.10,
        "ground spin peak {peak:.3} m outside SB4E01 range"
    );
}

#[test]
fn source_cloud_air_spin_and_jump_from_cloud_match_sb4e01() {
    let c = source_cloud_world();
    let mut s = State::new(&c, 0);
    for _ in 0..50 {
        s.step(&c, &[0.0; 5]);
    }
    let y0 = s.position.y;
    // Jump for 9 controls (18 frames), then spin in midair, land on cloud, then jump off cloud.
    for _ in 0..9 {
        s.step(&c, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    }
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    let mut spin_peak = 0.0_f32;
    for _ in 0..48 {
        s.step(&c, &[0.0; 5]);
        spin_peak = spin_peak.max(s.position.y - y0);
    }
    assert!(s.grounded, "Mario must land on his spawned cloud");
    assert_eq!(s.cloud_charges, 2);
    assert!(
        (spin_peak - 5.20).abs() < 0.25,
        "air spin peak {spin_peak:.3} m diverged from SB4E01"
    );
    // Jump off the cloud (must NOT be clipped by galaxy_roof::roof_cuts!).
    let mut cloud_jump_peak = 0.0_f32;
    for i in 0..45 {
        s.step(&c, &[0.0, 0.0, f32::from(i < 22), 0.0, 0.0]);
        cloud_jump_peak = cloud_jump_peak.max(s.position.y - y0);
    }
    // Live Dolphin SB4E01 jump_from_cloud peak is 8.23 m.
    assert!(
        (cloud_jump_peak - 8.15).abs() < 0.25,
        "jump_from_cloud peak {cloud_jump_peak:.3} m diverged from SB4E01"
    );
}

#[test]
fn source_cloud_non_cloud_mario_touch_destroys_cloud() {
    let c = source_cloud_world();
    let mut s = State::new(&c, 0);
    for _ in 0..50 {
        s.step(&c, &[0.0; 5]);
    }
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    for _ in 0..20 {
        s.step(&c, &[0.0; 5]);
    }
    assert_eq!(s.cloud_platforms.len(), 1);
    assert!(s.grounded);
    // Lose Cloud form (e.g. damage); standing on the cloud destroys it (`receiveOtherMsg`).
    s.cloud_form = false;
    s.avatar.clear_power();
    s.step(&c, &[0.0; 5]);
    assert!(
        s.cloud_platforms.is_empty(),
        "non-Cloud Mario touching SpinCloudBlock must destroy it"
    );
}

#[test]
fn source_cloud_allows_double_jump_at_mario_speed_with_half_descent() {
    let c = source_cloud_world();
    let mut s = State::new(&c, 0);
    for _ in 0..50 {
        s.step(&c, &[0.0; 5]);
    }
    let y0 = s.position.y;
    // Tap single jump and land, then immediately hold jump on landing for a double jump (15.6 m/s).
    s.step(&c, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    for _ in 0..60 {
        s.step(&c, &[0.0; 5]);
        if s.grounded {
            break;
        }
    }
    assert!(s.grounded);
    let mut double_peak = 0.0_f32;
    for i in 0..50 {
        s.step(&c, &[0.0, 0.0, f32::from(i < 25), 0.0, 0.0]);
        double_peak = double_peak.max(s.position.y - y0);
    }
    // Single jump hold peaks at ~3.32 m; double jump (26 u/f = 15.6 m/s) peaks at ~3.88 m.
    assert!(
        double_peak > 3.70 && double_peak < 4.05,
        "Cloud Mario double jump peak {double_peak:.3} m did not reach 26 u/f height"
    );
}

#[test]
fn source_laws_cloud_wind_drifts_cloud_and_carries_rider_and_enemy_destroys_cloud() {
    let mut level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "cloud_wind_enemy",
        "name": "Cloud Wind & Enemy",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-50.0, -50.0, -50.0], "max": [50.0, 50.0, 50.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
        "cloud": {
            "charges": 3,
            "lifetime": 10.0,
            "size": [3.0, 0.25, 2.0],
            "gravity_scale": 0.65,
            "source_laws": true,
            "wind": [3.0, 0.0, 0.0]
        },
        "collectibles": [{"id": "flower", "kind": "cloud_flower", "position": [0.0, 0.5, 0.0], "radius": 0.75}],
        "enemies": [{"id": "e1", "kind": "goomba", "position": [20.0, 0.5, 0.0], "radius": 0.6, "health": 1}]
    }))
    .unwrap();
    let c = CompiledLevel::new(level.clone(), "").unwrap();
    let mut s = State::new(&c, 0);
    for _ in 0..6 {
        s.step(&c, &[0.0; 5]);
    }
    assert!(s.cloud_form && s.grounded);
    // Ground spin spawns cloud; after 24 controls Transform + initial spring dip settle cleanly.
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    for _ in 0..24 {
        s.step(&c, &[0.0; 5]);
    }
    assert_eq!(s.cloud_platforms.len(), 1);
    assert!(
        s.grounded && s.position.y > 1.5,
        "expected rider lifted onto cloud, pos={}",
        s.position
    );
    let x0 = s.position.x;
    for _ in 0..30 {
        s.step(&c, &[0.0; 5]);
    }
    assert!(
        (s.position.x - x0 - 3.0).abs() < 0.35,
        "expected cloud wind to carry rider ~3.0 m along +X: {x0} -> {}",
        s.position.x
    );

    // Enemy overlapping a solid SpinCloudBlock destroys it (`receiveMsgEnemyAttack`).
    // Place the enemy down-wind along +X (outside Mario's initial spin reach) so the solid
    // cloud drifts into it and is destroyed on contact.
    level.enemies[0].position = Vec3::new(3.2, 1.6, 0.0);
    let c2 = CompiledLevel::new(level, "").unwrap();
    let mut s2 = State::new(&c2, 0);
    for _ in 0..6 {
        s2.step(&c2, &[0.0; 5]);
    }
    s2.step(&c2, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    for _ in 0..30 {
        s2.step(&c2, &[0.0; 5]);
    }
    assert!(
        s2.cloud_platforms.is_empty(),
        "enemy touching solid SpinCloudBlock must destroy it"
    );
}
