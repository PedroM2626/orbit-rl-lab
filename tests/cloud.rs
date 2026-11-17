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
