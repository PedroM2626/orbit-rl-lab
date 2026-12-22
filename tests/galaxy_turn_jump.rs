//! Jumps that depend on the last frames of a run in Super Mario Galaxy: the one that turns him right
//! round (Mario::tryTurnJump), the one just past an edge, and the low roof that stops a run.
#![recursion_limit = "256"]
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
const AHEAD: [f32; 2] = [0., -1.];
const SLANTED: [f32; 2] = [-HALF, -HALF];
const BACK: [f32; 2] = [0., 1.];

/// A floor from z = 100 to z = `end`.
fn arena_value(end: f32, view: Value) -> Value {
    let mut value = json!({
        "schema_version": 1, "id": "turn_jump", "name": "Turn jump",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.5 * (100.0 + end)],
                       "size": [150.0, 1.0, 100.0 - end]}],
        "player_physics": {
            "galaxy_wall": {}, "galaxy_foot": {"stance": {}}, "terminal_speed": 21.0,
            "galaxy_air": {"frame_law": {}}, "galaxy_jump": {},
            "stationary_jump_response": {
                "launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2.0},
            "ground_response": {
                "start_speed": 0.0, "drive": 21.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
                "top_speed": 7.8, "undriven_drag": 2.92,
                "galaxy_walk": {
                    "top": 7.8, "slow_start_frames": 10, "inertia_stop": 0.94, "inertia_max": 0.9,
                    "inertia_start": 0.95, "inertia_release": 0.5, "inertia_after_jump": 0.8,
                    "inertia_over_speed": 0.8, "after_jump_frames": 30,
                    "targets": [0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
                    "raise": [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
                    "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98],
                    "stick_delay_frames": 1, "turn": {}}}}
    });
    if !view.is_null() {
        value["player_physics"]["galaxy_foot"]["view"] = view;
    }
    value
}

fn compiled(value: Value) -> CompiledLevel {
    let level: Level = serde_json::from_value(value).unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn arena(end: f32, view: Value) -> CompiledLevel {
    compiled(arena_value(end, view))
}

fn step(c: &CompiledLevel, s: &mut State, stick: [f32; 2], jump: bool) {
    s.step(c, &[stick[0], stick[1], f32::from(jump), 0., 0.]);
}

/// Runs through `sticks` (each for some controls), then presses the button with the stick at
/// `last`. The states after the press and after the controls that follow it, with it let go.
fn press(c: &CompiledLevel, sticks: &[([f32; 2], usize)], last: [f32; 2]) -> Vec<State> {
    let mut s = State::new(c, 0);
    for &(stick, controls) in sticks {
        for _ in 0..controls {
            step(c, &mut s, stick, false);
        }
    }
    assert!(s.grounded, "{:?}", s.position);
    let mut states = vec![s.clone()];
    step(c, &mut s, last, true);
    states.push(s.clone());
    for _ in 0..4 {
        step(c, &mut s, last, false);
        states.push(s.clone());
    }
    states
}

#[test]
fn a_stick_pulled_back_with_the_button_turns_the_jump_right_round() {
    // Twisty Trials in Dolphin: (0, 0, 0), then (4.7, 64.0, 10.2) and (4.4, 60.4, 10.5) hundredths
    // a control, of which 4.7 come from the floor.
    let c = arena(-100., Value::Null);
    let s = press(&c, &[(SLANTED, 40), (AHEAD, 3)], BACK);
    let moved = |i: usize| s[i].position - s[i - 1].position;
    // The first frame still runs and the second hangs still.
    let along = |i: usize| moved(i).with_y(0.0).length();
    assert!((along(1) - 0.13).abs() < 0.01 && moved(1).y.abs() < 1e-3);
    assert!((moved(2).y - 0.631).abs() < 2e-3, "{}", moved(2));
    assert!((moved(3).y - 0.595).abs() < 2e-3, "{}", moved(3));
    assert!((along(2) - 0.1).abs() < 0.01, "{}", moved(2));
    assert!(moved(2).dot(moved(1)) < -0.95 * along(2) * along(1));
    // The button is free again, and that costs him nothing.
    assert!((s[3].velocity.y - s[4].velocity.y - 1.08).abs() < 0.01);
}

#[test]
fn a_steady_run_pulled_back_only_jumps() {
    // The game takes the way back from a stick let go, and a slanted one is a hair longer.
    let c = arena(-100., Value::Null);
    for sticks in [
        vec![(AHEAD, 40)],
        vec![(AHEAD, 40), (SLANTED, 3)],
        vec![(SLANTED, 40), (AHEAD, 8)],
    ] {
        let s = press(&c, &sticks, BACK);
        assert!(
            s[1].velocity.y < 13.3 && s[1].position.z < s[0].position.z,
            "{}",
            s[1].velocity
        );
    }
}

#[test]
fn the_stick_counts_as_the_camera_sees_it() {
    // Dolphin: 0.465 of the slanted stick points back against a run 12.8 degrees to its side, and
    // the game wants half. Seen from above it would be 0.53.
    let view = json!([0.0, -0.564, -0.8258]);
    let turns = |view: Value, last: [f32; 2]| {
        let c = arena(-100., view);
        let s = press(&c, &[([-HALF, -HALF], 40), (AHEAD, 1)], last);
        s[2].velocity.y > 17.0
    };
    let back = [-HALF, HALF];
    assert!(turns(json!(null), BACK) && turns(view.clone(), BACK));
    assert!(!turns(view, back));
}

#[test]
fn a_jump_just_past_an_edge_is_as_high() {
    let c = arena(-20., Value::Null);
    let mut s = State::new(&c, 0);
    for _ in 0..40 {
        step(&c, &mut s, AHEAD, false);
    }
    while s.grounded {
        step(&c, &mut s, AHEAD, false);
    }
    let from = s.position.y;
    step(&c, &mut s, AHEAD, true);
    // The whole speed at the second frame of the control, and the first still runs level.
    assert!((s.velocity.y - 13.2).abs() < 0.01, "{}", s.velocity);
    assert!((s.position.y - from - 13.2 / 60.0).abs() < 0.01);
}

/// A belt that carries him sideways under a slab whose underside is `room` above it.
fn under_a_roof(room: f32) -> Vec<State> {
    let mut value = arena_value(20., Value::Null);
    value["meshes"] = json!([
        {"id": "belt", "position": [0.0, 0.0, 0.0],
         "vertices": [[-60.0, 0.0, -60.0], [-60.0, 0.0, 20.0], [60.0, 0.0, 20.0], [60.0, 0.0, -60.0]],
         "triangles": [[0, 1, 2], [0, 2, 3]],
         "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0,
                    "path": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], "path_speed": 3.0}}]);
    let slab =
        json!({"id": "roof", "position": [23.0, room + 0.5, -20.0], "size": [20.0, 1.0, 70.0]});
    value["platforms"].as_array_mut().unwrap().push(slab);
    let c = compiled(value);
    let mut s = State::new(&c, 0);
    (0..60)
        .map(|_| {
            step(&c, &mut s, [1.0, 0.0], false);
            s.clone()
        })
        .collect()
}

#[test]
fn a_moving_floor_does_not_carry_him_under_a_low_roof() {
    let stops = |states: &[State]| {
        states
            .windows(2)
            .any(|w| w[0].velocity.x > 7.0 && w[1].velocity.x == 0.0)
    };
    assert!(stops(&under_a_roof(1.6)));
    assert!(!stops(&under_a_roof(2.5)));
}
