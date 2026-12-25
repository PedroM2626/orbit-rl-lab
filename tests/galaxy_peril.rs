//! Edges over dangerous floors in Super Mario Galaxy (`galaxy_foot.stance.peril`,
//! Mario::isCurrentShadowFloorDangerAction).
#![recursion_limit = "256"]
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const RUN: [f32; 5] = [1., 0., 0., 0., 0.];
const JUMP: [f32; 5] = [1., 0., 1., 0., 0.];

/// A floor that ends at x = 6, three metres above another one.
fn shelf(peril: bool, below: &str) -> CompiledLevel {
    let square = |from: f32, to: f32, y: f32| {
        json!([[from, y, -30], [to, y, -30], [to, y, 30], [from, y, 30]])
    };
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "peril", "name": "Peril",
        "physics_profile": "galaxy", "spawn": {"position": [-6.0, 0.6, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "meshes": [
            {"id": "shelf", "vertices": square(-54.0, 6.0, 0.0), "triangles": [[0, 2, 1], [0, 3, 2]]},
            {"id": "below", "vertices": square(-54.0, 60.0, -3.0), "triangles": [[0, 2, 1], [0, 3, 2]],
             "surfaces": [below, below]}],
        "player_physics": {
            "galaxy_foot": {"wall_radius": 0.6, "stance": {"ahead": true, "peril": peril}, "slope": {}},
            "galaxy_air": {"frame_law": {}}, "galaxy_jump": {"landing_stick": 0.9},
            "galaxy_shake": true, "galaxy_wall": {}, "terminal_speed": 21.0,
            "air_gravity_scale": 32.4 / 28.0,
            "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                                         "release_multiplier": 2.0},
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

/// Runs over the edge: the state at the first control in the air, the farthest step of a control
/// on the way there, and how far a control took him before the edge.
fn leaves(c: &CompiledLevel) -> (State, f32, f32) {
    let mut s = State::new(c, 0);
    let (mut run, mut most) = (0.0, 0f32);
    for _ in 0..200 {
        let from = s.position;
        s.step(c, &RUN);
        if !s.grounded {
            return (s, most, run);
        }
        let step = s.position.distance(from);
        if s.position.x < 5.0 {
            run = step;
        } else {
            most = most.max(step);
        }
    }
    panic!("he never left the floor");
}

#[test]
fn lava_below_an_edge_pushes_him_out() {
    let (_, most, run) = leaves(&shelf(true, "SURFACE_BURNING"));
    assert!(most > run + 0.02, "{most} after {run}");
    for c in [
        shelf(true, "KCL_GROUP_0"),
        shelf(false, "SURFACE_BURNING"),
        // A bottomless pit is not among the floors of the rule.
        shelf(true, "SURFACE_DEATH_PLANE"),
    ] {
        let (_, most, run) = leaves(&c);
        assert!(most < run + 0.005, "{most} after {run}");
    }
}

#[test]
fn lava_below_an_edge_leaves_no_time_for_a_late_jump() {
    for (below, jumps) in [("SURFACE_BURNING", false), ("KCL_GROUP_0", true)] {
        let c = shelf(true, below);
        let (mut s, _, _) = leaves(&c);
        s.step(&c, &JUMP);
        s.step(&c, &JUMP);
        assert_eq!(s.velocity.y > 5.0, jumps, "{below}: {}", s.velocity.y);
    }
}
