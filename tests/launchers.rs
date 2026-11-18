use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;
fn course() -> CompiledLevel {
    let l:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"launch","name":"Bound launch path","physics_profile":"galaxy",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-20,-20,-20],"max":[20,30,30]},
        "default_variant":"course","variants":[{"id":"course","goal_star":"end"}],
        "platforms":[{"id":"floor","position":[0,-0.5,5],"size":[30,1,30]}],
        "launchers":[{"id":"launch","position":[0,0.45,0],"radius":2,
            "path":[[0,0.45,0],[0,8,5],[0,0.45,10]],"uniform_parameter":true,"flight_seconds":1,"charge_seconds":0.1}],
        "collectibles":[{"id":"end","kind":"finish","position":[0,0.45,10],"radius":0.6}]
    })).unwrap();
    CompiledLevel::new(l, "course").unwrap()
}
#[test]
fn launch_needs_spin_binds_controls_and_reaches_a_finish_without_awarding_a_star() {
    let c = course();
    let mut a = State::new(&c, 0);
    let mut b = a.clone();
    for _ in 0..4 {
        a.step(&c, &[0.; 5]);
        assert_eq!(a.launch_elapsed, 0.0);
    }
    a.step(&c, &[0., 0., 0., 0., 1.]);
    b.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(a.launch_elapsed > 0.0);
    for _ in 0..40 {
        a.step(&c, &[0.; 5]);
        b.step(&c, &[1., 1., 1., 1., 0.]);
        assert!(a.position.distance(b.position) < 1e-5);
        if a.done() {
            break;
        }
    }
    assert!(a.success);
    assert_eq!(a.stars, 0);
    assert!(a.position.distance(Vec3::new(0., 0.45, 10.)) < 1.1);
}
#[test]
fn hidden_launch_state_is_preserved_by_a_snapshot_clone() {
    let c = course();
    let mut a = State::new(&c, 0);
    a.step(&c, &[0., 0., 0., 0., 1.]);
    for _ in 0..10 {
        a.step(&c, &[0.; 5]);
    }
    let mut b = a.clone();
    for _ in 0..40 {
        assert_eq!(a.step(&c, &[0.; 5]), b.step(&c, &[0.; 5]));
    }
    assert_eq!(a.json(&c), b.json(&c));
    assert!(a.success);
}
