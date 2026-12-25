//! Rocks of Super Mario Galaxy that roll once Mario stands on them (Petari AnmModelGroundOnMove,
//! `sampled_rotation.on_contact`).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const REST: [f32; 5] = [0.; 5];

/// A slab that turns about X by five hundredths of a radian a control, from the second one, up to
/// a quarter; and a floor beside it.
fn rock() -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "roll", "name": "Roll",
        "physics_profile": "galaxy", "spawn": {"position": [8.0, 0.6, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "platforms": [{"id": "floor", "position": [8.0, -0.5, 0.0], "size": [6.0, 1.0, 6.0]}],
        "meshes": [{
            "id": "rock", "vertices": [[-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4]],
            "triangles": [[0, 2, 1], [0, 3, 2]], "position": [0.0, 0.0, 0.0],
            "motion": {"kind": "rotate", "axis": [1.0, 0.0, 0.0], "speed": 0.0, "phase": 0.0,
                       "sampled_rotation": {"angles": [0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25],
                                            "cycle_start": 6, "on_contact": true}}}],
        "player_physics": {"galaxy_foot": {"stance": {"ahead": true}}}
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn a_rock_waits_for_him_and_then_rolls_to_its_end() {
    let c = rock();
    let mut s = State::new(&c, 0);
    for _ in 0..60 {
        s.step(&c, &REST);
    }
    assert!(s.grounded);
    let floor = s.position.y;
    s.position = glam::Vec3::new(0.0, 1.2, -2.0);
    s.velocity = glam::Vec3::ZERO;
    s.grounded = false;
    let lands = (0..60).find(|_| {
        s.step(&c, &REST);
        s.grounded
    });
    assert!(lands.is_some());
    // It lay still while he was elsewhere: at its end it stands half a metre higher here.
    let level = s.position.y;
    assert!(level < floor + 0.3, "{level} {floor}");
    let slope = |s: &State| ((s.position.y - floor) / s.position.z).atan().abs();
    let mut steepest = 0f32;
    for _ in 0..30 {
        s.step(&c, &REST);
        if s.grounded {
            steepest = steepest.max(slope(&s));
        }
    }
    assert!((steepest - 0.25).abs() < 0.03, "{steepest}");
}
