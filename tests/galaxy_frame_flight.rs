//! The optional air control of the decompilation (`player_physics.galaxy_air.frame_law`) in whole
//! runs of the simulator. Its per-frame arithmetic has its own tests in `sim::galaxy_flight`.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

/// A 7.8 m/s run on a floor that ends `floor` metres ahead, over the void.
fn arena(floor: f32, law: Value) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "frame_flight", "name": "Frame flight",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, floor - 150.0],
                       "size": [60.0, 1.0, 300.0]}],
        "player_physics": {
            "galaxy_air": {"frame_law": law}, "air_gravity_scale": 32.4 / 25.0,
            "ground_response": {
                "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
                "top_speed": 7.8, "crouch_keeps_run_above": 4.0, "undriven_drag": 2.92
            }
        }
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

/// Level speeds of a jump at full speed: the run, then every control in the air (two frames).
fn jump(c: &CompiledLevel, stick: f32, controls: usize) -> (f32, Vec<f32>) {
    let mut s = State::new(c, 0);
    for _ in 0..80 {
        s.step(c, &[0., 1., 0., 0., 0.]);
    }
    let run = s.velocity.z;
    let mut speeds = Vec::new();
    for _ in 0..controls {
        s.step(c, &[0., stick, 1., 0., 0.]);
        assert!(!s.grounded, "{controls} {speeds:?} {:?}", s.position);
        speeds.push(s.velocity.z);
    }
    (run, speeds)
}

#[test]
fn a_jump_starts_slower_than_the_run_and_loses_speed_from_a_fixed_frame() {
    let (run, speeds) = jump(&arena(190.0, json!({})), 1.0, 20);
    assert!((run - 7.8).abs() < 0.02, "{run}");
    // 12.5 of the run's 13 units per frame, then the stick's small gain on every frame.
    assert!((speeds[1] - 7.5 - 0.078 * 3.0).abs() < 0.05, "{speeds:?}");
    // Up to the frame limit he only gains. Later 0.98 a frame wins over the gain.
    assert!(speeds[1..7].windows(2).all(|w| w[1] > w[0]), "{speeds:?}");
    let late = &speeds[14..];
    assert!(late.windows(2).all(|w| w[1] < w[0]), "{speeds:?}");
}

#[test]
fn the_speed_falls_over_the_void_as_it_does_over_a_floor() {
    let ahead = 80.0 / 30.0 * 7.8;
    let over_floor = jump(&arena(190.0, json!({})), 1.0, 20).1;
    let over_void = jump(&arena(ahead + 1.0, json!({})), 1.0, 20).1;
    for (a, b) in over_floor.iter().zip(&over_void) {
        assert!((a - b).abs() < 1e-3, "{a} {b}");
    }
}

#[test]
fn a_stick_pulled_back_brakes_and_the_law_is_off_by_default() {
    let c = arena(190.0, json!({}));
    let (_, ahead) = jump(&c, 1.0, 12);
    let (_, back) = jump(&c, -1.0, 12);
    assert!(back[11] < 0.6 * ahead[11], "{back:?} {ahead:?}");
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "plain", "name": "Plain", "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 40.0, 50.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
        "player_physics": {"galaxy_air": {}}
    }))
    .unwrap();
    assert!(level
        .player_physics
        .unwrap()
        .galaxy_air
        .unwrap()
        .frame_law
        .is_none());
    let text = serde_json::to_string(&level).unwrap();
    assert!(
        !text.contains("frame_law"),
        "the option must not change existing files"
    );
}

/// Whether a crouch pressed `wait` controls after take-off starts a pound, which falls straight.
fn pounds(c: &CompiledLevel, long: bool, wait: usize) -> bool {
    let mut s = State::new(c, 0);
    for _ in 0..80 {
        s.step(c, &[0., 1., 0., 0., 0.]);
    }
    s.step(c, &[0., 1., 1., long as u8 as f32, 0.]);
    for _ in 1..wait {
        s.step(c, &[0., 1., 1., 0., 0.]);
    }
    assert!(!s.grounded);
    for _ in 0..2 {
        s.step(c, &[0., 1., 0., 1., 0.]);
    }
    s.grounded || s.velocity.y < -20.0
}

#[test]
fn a_pound_needs_one_metre_of_height_and_never_leaves_a_long_jump() {
    let c = arena(190.0, json!({}));
    assert!(!pounds(&c, false, 1));
    assert!(pounds(&c, false, 8));
    assert!(!pounds(&c, true, 8));
    // Without the frame law he pounds at any height, as before.
    let mut level = c.level.clone();
    let air = level.player_physics.as_mut().unwrap().galaxy_air.as_mut();
    air.unwrap().frame_law = None;
    let c = CompiledLevel::new(level, "").unwrap();
    assert!(pounds(&c, false, 1) && pounds(&c, true, 8));
}
