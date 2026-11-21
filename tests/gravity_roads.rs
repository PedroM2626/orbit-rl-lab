//! Source-rate tractor beams must advance the world and release on real signals.
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({"schema_version":1,"id":"road","name":"Tractor beam",
        "physics_profile":"galaxy","max_steps":3000,
        "spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-1000,-1000,-1000],"max":[1000,1000,1000]},
        "gravity_roads":[{"id":"beam","position":[0,10,0],"axis":[0,1,0],
            "length":20,"radius":2.5,"unit_scale":0.01}]})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn automatic_bind_uses_sixty_hz_acceleration_and_ignores_ordinary_controls() {
    let c = compile(fixture());
    let mut idle = State::new(&c, 0);
    let mut controlled = idle.clone();
    idle.step(&c, &[0.; 5]);
    controlled.step(&c, &[1.; 5]);
    assert_eq!(idle.json(&c)["gravity_road"], json!("beam"));
    assert!((idle.position.y - 0.51).abs() < 1e-5);
    assert!(idle.position.distance(controlled.position) < 1e-6);
    assert!(!idle.grounded);
    for _ in 0..4 {
        idle.step(&c, &[0.; 5]);
    }
    assert!((idle.position.y - 1.55).abs() < 1e-5);
    assert!((idle.velocity.y - 12.0).abs() < 1e-5);
}

#[test]
fn sensor_has_finite_radius_and_extent_and_variant_filter() {
    let c = compile(fixture());
    for position in [
        Vec3::new(3.1, 0.45, 0.),
        Vec3::new(0., 14., 0.),
        Vec3::new(0., -14., 0.),
    ] {
        let mut s = State::new(&c, 0);
        s.position = position;
        s.step(&c, &[0.; 5]);
        assert!(s.json(&c)["gravity_road"].is_null());
    }
    let mut v = fixture();
    v["variants"] = json!([{"id":"on"},{"id":"off"}]);
    v["gravity_roads"][0]["variants"] = json!(["on"]);
    let c = CompiledLevel::new(serde_json::from_value(v).unwrap(), "off").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert!(s.json(&c)["gravity_road"].is_null());
}

#[test]
fn switch_releases_and_disables_beam_while_world_clock_keeps_advancing() {
    let mut v = fixture();
    v["gravity_roads"][0]["disappear_signal"] = json!("end");
    v["switch_areas"] =
        json!([{"id":"release","signal":"end","position":[0,2,0],"size":[4,2,4],"mode":"latch"}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..12 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.json(&c)["gravity_road"].is_null());
    assert_eq!(s.json(&c)["disabled_gravity_roads"], json!(["beam"]));
    assert!((s.time - 12.0 / 30.0).abs() < 1e-5);
    s.position = Vec3::new(0., 0.45, 0.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; 5]);
    assert!(s.json(&c)["gravity_road"].is_null());
}

#[test]
fn timeout_releases_and_snapshot_preserves_hidden_speed_and_timeout() {
    let c = compile(fixture());
    let mut s = State::new(&c, 0);
    for _ in 0..7 {
        s.step(&c, &[0.; 5]);
    }
    let snapshot = s.clone();
    for _ in 0..893 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.json(&c)["gravity_road"].is_null());
    assert!((s.velocity.y - 1.2).abs() < 1e-4);
    assert!((s.time - 30.).abs() < 0.01);
    let expected = s.json(&c);
    s = snapshot;
    for _ in 0..893 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.json(&c), expected);
}

#[test]
fn invalid_beams_and_missing_signal_writer_fail_validation() {
    for patch in [
        json!({"axis":[0,0,0]}),
        json!({"length":0}),
        json!({"radius":-1}),
        json!({"unit_scale":0}),
        json!({"disappear_signal":"missing"}),
    ] {
        let mut v = fixture();
        for (key, value) in patch.as_object().unwrap() {
            v["gravity_roads"][0][key] = value.clone();
        }
        assert!(CompiledLevel::new(serde_json::from_value(v).unwrap(), "").is_err());
    }
}
