//! The head of Mario in Super Mario Galaxy (`galaxy_foot.stance.head`, Mario::checkHeadPoint).
#![recursion_limit = "256"]
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const RUN: [f32; 5] = [1., 0., 0., 0., 0.];

/// A floor on which gravity turns towards -Z where x is above 5: from there the floor is a wall.
fn hall(head: bool) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "head", "name": "Head",
        "physics_profile": "galaxy", "spawn": {"position": [-5.0, 0.6, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0], "retain_direction": true},
        "gravity_fields": [{
            "id": "turned", "kind": "uniform", "center": [45.0, 0.0, 0.0],
            "vector": [0.0, 0.0, -28.0], "strength": 28.0, "priority": 1, "radius": 0.01,
            "region_shape": "box", "region_center": [45.0, 0.0, 0.0],
            "half_extents": [40.0, 40.0, 40.0]}],
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "meshes": [{"id": "floor", "vertices": [[-60, 0, -60], [60, 0, -60], [60, 0, 60], [-60, 0, 60]],
                    "triangles": [[0, 2, 1], [0, 3, 2]]}],
        "player_physics": {
            "galaxy_foot": {"wall_radius": 0.6, "stance": {"ahead": true, "head": head}, "slope": {}},
            "galaxy_air": {"frame_law": {}}, "galaxy_jump": {"landing_stick": 0.9},
            "galaxy_shake": true, "galaxy_wall": {}, "terminal_speed": 21.0,
            "air_gravity_scale": 32.4 / 28.0,
            "ground_response": {
                "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
                "top_speed": 7.8, "undriven_drag": 2.92,
                "galaxy_walk": {
                    "top": 7.8, "slow_start_frames": 10, "inertia_stop": 0.94,
                    "inertia_max": 0.9, "inertia_start": 0.95, "inertia_release": 0.85,
                    "inertia_after_jump": 0.8, "inertia_over_speed": 0.8, "after_jump_frames": 30,
                    "targets": [0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
                    "raise": [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
                    "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98], "stick_delay_frames": 1,
                    "turn": {}}
            }
        }
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

/// How far a run gets along the floor in the five controls after gravity has turned, and its
/// highest speed there.
fn thrown(head: bool) -> (f32, f32) {
    let c = hall(head);
    let mut s = State::new(&c, 0);
    let turns = (0..200).find(|_| {
        s.step(&c, &RUN);
        s.up.z > 0.99
    });
    assert!(turns.is_some(), "gravity never turned");
    let (from, mut fast) = (s.position.x, 0f32);
    for _ in 0..5 {
        s.step(&c, &RUN);
        fast = fast.max(s.velocity.x);
    }
    (s.position.x - from, fast)
}

#[test]
fn a_run_shoots_ahead_where_gravity_makes_its_floor_a_wall() {
    // The push of 40 cm per frame and the run of 7.8 m/s, square to it, both go along the floor.
    let (far, fast) = thrown(true);
    let whole = (0.4f32 * 60.0).hypot(7.8);
    assert!((fast - whole).abs() < 0.05, "{fast} {whole}");
    assert!(far > 1.9, "{far}");
    let (far, fast) = thrown(false);
    assert!(far < 0.1 && fast < 0.1, "{far} {fast}");
}
