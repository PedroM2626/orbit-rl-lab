//! The slide on steep floors in Super Mario Galaxy (`galaxy_foot.slope`).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const REST: [f32; 5] = [0.; 5];

fn try_level(degrees: f32, slope: Value) -> Result<CompiledLevel, String> {
    // A floor through the origin that goes down towards +x.
    let (fall, run) = (degrees.to_radians().sin(), degrees.to_radians().cos());
    let at = |d: f32, z: f32| json!([d * run, -d * fall, z]);
    let mut foot = json!({"stance": {}});
    if !slope.is_null() {
        foot["slope"] = slope;
    }
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "slope", "name": "Slope",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 1.0, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-200.0, -200.0, -200.0], "max": [200.0, 200.0, 200.0]},
        "platforms": [],
        "meshes": [{"id": "floor",
                    "vertices": [at(-50.0, -40.0), at(-50.0, 40.0), at(150.0, 40.0), at(150.0, -40.0)],
                    "triangles": [[0, 1, 2], [0, 2, 3]]}],
        "player_physics": {
            "galaxy_foot": foot, "terminal_speed": 21.0, "galaxy_air": {"frame_law": {}},
            "ground_response": {
                "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
                "top_speed": 7.8, "undriven_drag": 2.92}}
    }))
    .map_err(|error| error.to_string())?;
    CompiledLevel::new(level, "").map_err(|error| error.to_string())
}

fn landed(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..60 {
        s.step(c, &REST);
        if s.grounded {
            return s;
        }
    }
    panic!("no floor under {}", s.position);
}

#[test]
fn he_slides_down_a_steep_floor_and_gains_speed_as_in_the_game() {
    let c = try_level(50.0, json!({})).unwrap();
    let mut s = landed(&c);
    let mut speeds = Vec::new();
    for _ in 0..12 {
        s.step(&c, &REST);
        assert!(s.grounded);
        speeds.push(s.velocity.length());
    }
    // 0.01 units per frame and degree: 50 degrees give 0.6 m/s in a control.
    for pair in speeds[2..].windows(2) {
        assert!((pair[1] - pair[0] - 0.6).abs() < 0.02, "{speeds:?}");
    }
    assert!(s.velocity.x > 0.0 && s.velocity.y < 0.0 && s.velocity.z.abs() < 1e-3);
}

#[test]
fn the_slide_settles_near_its_top_speed() {
    let c = try_level(50.0, json!({})).unwrap();
    let mut s = landed(&c);
    for _ in 0..90 {
        s.step(&c, &REST);
    }
    // 22 units per frame, and what a frame adds against the fifth that it loses above that.
    let speed = s.velocity.length();
    assert!((13.2..15.2).contains(&speed), "{speed}");
}

#[test]
fn the_stick_moves_the_slide_sideways() {
    let c = try_level(50.0, json!({})).unwrap();
    let mut s = landed(&c);
    for _ in 0..60 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
    }
    assert!((s.velocity.z.abs() - 6.0).abs() < 0.2, "{}", s.velocity);
}

#[test]
fn a_flatter_floor_and_a_level_without_the_rule_hold_him() {
    for (degrees, slope) in [(40.0, json!({})), (50.0, Value::Null)] {
        let c = try_level(degrees, slope).unwrap();
        let mut s = landed(&c);
        let start = s.position;
        for _ in 0..30 {
            s.step(&c, &REST);
        }
        assert!(
            s.position.distance(start) < 0.6,
            "{degrees}: {}",
            s.position
        );
    }
}

#[test]
fn bad_settings_are_refused() {
    for slope in [
        json!({"steep": 95.0}),
        json!({"steep": 70.0}),
        json!({"assist": 1.5}),
        json!({"accel": -1.0}),
    ] {
        assert!(try_level(50.0, slope).is_err());
    }
}

/// He runs or slides on a floor of 50 degrees with `stick` for `controls`, then jumps and holds
/// `later`. Returns the states of the flight.
fn jumps(stick: [f32; 2], controls: usize, later: [f32; 2]) -> Vec<State> {
    let c = try_level(50.0, json!({})).unwrap();
    let mut s = landed(&c);
    for _ in 0..controls {
        s.step(&c, &[stick[0], stick[1], 0., 0., 0.]);
    }
    let mut flight = Vec::new();
    s.step(&c, &[stick[0], stick[1], 1., 0., 0.]);
    for _ in 0..14 {
        s.step(&c, &[later[0], later[1], 0., 0., 0.]);
        flight.push(s.clone());
    }
    flight
}

#[test]
fn a_jump_against_a_steep_floor_is_higher_and_ignores_the_stick() {
    // The stick uphill, then across the slope.
    let flight = jumps([-1., 0.], 2, [0., 1.]);
    assert!(flight.iter().all(|s| !s.grounded));
    let level = |s: &State| (s.velocity.x, s.velocity.z);
    for s in &flight {
        assert!((level(s).0 - level(&flight[0]).0).abs() < 1e-3);
        assert!((level(s).1 - level(&flight[0]).1).abs() < 1e-3);
    }
}

#[test]
fn a_jump_down_a_slide_takes_it_along() {
    let flight = jumps([1., 0.], 20, [1., 0.]);
    assert!(flight.iter().all(|s| !s.grounded));
    assert!(flight[0].velocity.x > 5.0, "{}", flight[0].velocity);
}
