//! The slide on steep floors in Super Mario Galaxy (`galaxy_foot.slope`).
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const REST: [f32; 5] = [0.; 5];

fn try_level(degrees: f32, slope: Value) -> Result<CompiledLevel, String> {
    try_walk(degrees, slope, Value::Null)
}

fn try_walk(degrees: f32, slope: Value, walk: Value) -> Result<CompiledLevel, String> {
    try_view(degrees, slope, walk, Value::Null)
}

fn try_view(degrees: f32, slope: Value, walk: Value, view: Value) -> Result<CompiledLevel, String> {
    // A floor through the origin that goes down towards +x.
    let (fall, run) = (degrees.to_radians().sin(), degrees.to_radians().cos());
    let at = |d: f32, z: f32| json!([d * run, -d * fall, z]);
    let mut foot = json!({"stance": {}});
    if !slope.is_null() {
        foot["slope"] = slope;
    }
    let mut value = json!({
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
    });
    if !walk.is_null() {
        value["player_physics"]["ground_response"]["galaxy_walk"] = walk;
    }
    if !view.is_null() {
        value["player_physics"]["galaxy_foot"]["view"] = view;
    }
    let level: Level = serde_json::from_value(value).map_err(|error| error.to_string())?;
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
    jumps_with(json!({}), stick, controls, later)
}

fn jumps_with(rule: Value, stick: [f32; 2], controls: usize, later: [f32; 2]) -> Vec<State> {
    let c = try_level(50.0, rule).unwrap();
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

#[test]
fn a_weak_jump_can_keep_the_slide() {
    // He slides down with the stick uphill, which makes the jump a weak one.
    let speed = |rule: Value| jumps_with(rule, [-1., 0.], 20, [-1., 0.])[0].velocity;
    let without = speed(json!({"weak_run": 0.0}));
    let with = speed(json!({"weak_run": 0.0, "weak_slide": 1.0}));
    assert!((with.y - without.y).abs() < 1e-3);
    assert!(without.x.abs() < 0.5, "{without}");
    // What presses him into the floor takes a part of it.
    let slides = 10.0 * 50f32.to_radians().cos();
    assert!(with.x > 1.0 && with.x < slides, "{with}");
}

fn walk() -> Value {
    json!({
        "top": 7.8, "slow_start_frames": 10, "inertia_stop": 0.94, "inertia_max": 0.9,
        "inertia_start": 0.95, "inertia_release": 0.85, "inertia_after_jump": 0.8,
        "inertia_over_speed": 0.8, "after_jump_frames": 30,
        "targets": [0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
        "raise": [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
        "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98], "stick_delay_frames": 1, "turn": {}})
}

#[test]
fn a_run_away_from_the_camera_follows_its_view_laid_on_the_floor() {
    // Twisty Trials looks 34.3 degrees down. In 2,467 recorded controls on floors of up to
    // 44 degrees this heading is off by 0.1 degrees in the median.
    let view = json!([0.0, -0.564, -0.8258]);
    let c = try_view(30.0, json!({}), walk(), view).unwrap();
    let run = |stick: [f32; 2]| {
        let mut s = landed(&c);
        for _ in 0..60 {
            s.step(&c, &[stick[0], stick[1], 0., 0., 0.]);
        }
        s.velocity
    };
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let ahead = run([0., -1.]);
    // The level heading, before the floor tilts the velocity.
    let heading = |v: Vec3| -v.x / v.z / (cos * cos);
    assert!(
        (heading(ahead) - 0.564 / 0.8258 * sin * cos).abs() < 2e-3,
        "{ahead}"
    );
    assert!((ahead.length() - 7.8).abs() < 0.05, "{ahead}");
    // A slanting stick keeps its heading.
    let aslant = run([0.6, -0.8]);
    assert!((heading(aslant) - 0.75).abs() < 2e-3, "{aslant}");
}

#[test]
fn a_run_slantwise_over_a_tilted_floor_keeps_its_heading() {
    let c = try_walk(30.0, json!({}), walk()).unwrap();
    let mut s = landed(&c);
    for _ in 0..60 {
        s.step(&c, &[-0.8, 0.6, 0., 0., 0.]);
    }
    // The game moves him by the front laid once on the floor, and leaves the front alone.
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let normal = Vec3::new(sin, cos, 0.);
    let front = Vec3::new(-0.8, 0., 0.6);
    let laid = (front - normal * front.dot(normal)).normalize();
    assert!(s.grounded);
    assert!(s.facing.distance(front) < 0.01, "{}", s.facing);
    assert!((s.velocity.length() - 7.8).abs() < 0.05, "{}", s.velocity);
    assert!(
        s.velocity.normalize().distance(laid) < 0.01,
        "{}",
        s.velocity
    );
}
