use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({"schema_version":1,"id":"ds_jump","name":"ROM jump parameters","physics_profile":"mario64_ds",
        "spawn":{"position":[0,0.45,0]},"gravity":{"mode":"uniform","vector":[0,-36,0]},
        "bounds":{"min":[-1000,-100,-1000],"max":[1000,200,1000]},
        "platforms":[{"id":"ground","position":[0,-0.5,0],"size":[1800,1,1800]}],
        "player_physics":{"run_speed":9.6,"jump_speeds":[12.6,15.6,20.7],"jump_run_factor":0.25,
            "jump_horizontal_factor":0.7998047,"triple_min_speed":6,"combo_min_speed":0,
            "combo_seconds":0.26666667,"combo_from_landing":true,"backflip_speed":18.6,
            "backflip_horizontal":4.8,"wall_jump_speed":18.6,"wall_jump_horizontal":7.2,
            "long_jump_speed":9,"long_jump_forward":18,"long_jump_multiplier":1.5,
            "long_jump_gravity_scale":0.5,"long_jump_preserve_speed":true,"terminal_speed":22.5}})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn running_triple_jump_uses_rom_forces_run_bonus_and_a_landing_based_combo_window() {
    let c = compile(fixture());
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let mut peaks = vec![];
    for _ in 0..3 {
        let floor = s.position.y;
        let mut peak = floor;
        s.step(&c, &[1., 0., 1., 0., 0.]);
        for _ in 0..100 {
            peak = peak.max(s.position.y);
            if s.grounded {
                break;
            }
            s.step(&c, &[1., 0., 1., 0., 0.]);
        }
        assert!(s.grounded);
        peaks.push(peak - floor);
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(peaks[0] > 2.9 && peaks[0] < 3.3, "{peaks:?}");
    assert!(peaks[1] > 4.1 && peaks[1] < 4.7, "{peaks:?}");
    assert!(peaks[2] > 7.0 && peaks[2] < 7.7, "{peaks:?}");
}

#[test]
fn ported_ds_movement_walks_jumps_and_stays_on_the_floor_between() {
    let mut level = fixture();
    level["player_physics"]["ds_motion"] = json!(true);
    let c = compile(level);
    let mut s = State::new(&c, 0);
    // A game unit per 30 Hz control, in metres per second.
    let unit = 0.3;
    for _ in 0..30 {
        s.step(&c, &[0., 0., 0., 0., 0.]);
    }
    for _ in 0..30 {
        s.step(&c, &[0., 0., 0., 0., 0.]);
        assert!(s.grounded, "standing: {:?}", s.position);
    }
    // The first control starts the walk; each later one gains a unit up to 40 times Mario's factor.
    for k in 1..=60 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
        assert!(s.grounded, "running: {:?}", s.position);
        let expected = ((k - 1) as f32).min(36.0) * unit;
        assert!(
            (s.velocity.x - expected).abs() < 0.05,
            "{k}: {:?}",
            s.velocity
        );
    }
    for _ in 0..60 {
        s.step(&c, &[0., 0., 0., 0., 0.]);
        assert!(s.grounded, "stopping: {:?}", s.position);
    }
    assert!(s.velocity.length() < 0.01, "{:?}", s.velocity);
    // A held standing jump: 2.415 m, then the floor holds him again.
    let floor = s.position.y;
    let mut peak = floor;
    s.step(&c, &[0., 0., 1., 0., 0.]);
    assert!(!s.grounded);
    while !s.grounded {
        peak = peak.max(s.position.y);
        s.step(&c, &[0., 0., 1., 0., 0.]);
        assert!(s.position.y > floor - 0.05, "{:?}", s.position);
    }
    assert!((peak - floor - 2.415).abs() < 0.02, "{}", peak - floor);
    for _ in 0..30 {
        s.step(&c, &[0., 0., 0., 0., 0.]);
        assert!(s.grounded, "landed: {:?}", s.position);
        assert!((s.position.y - floor).abs() < 0.02, "{:?}", s.position);
    }
}

/// The flat floor with the DS movement, played by `character`.
fn ds_character(character: &str) -> (CompiledLevel, State) {
    let mut level = fixture();
    level["player_physics"]["ds_motion"] = json!(true);
    level["physics_profile"] = json!("mario64_ds");
    level["character"] = json!(character);
    let c = compile(level);
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    (c, s)
}

#[test]
fn ported_ds_movement_gives_each_character_its_own_run_back_flip_and_flutter() {
    // The top run is 40 game units a control by each speed factor.
    for (character, speed) in [
        ("mario", 10.8),
        ("luigi", 9.6),
        ("wario", 9.0),
        ("yoshi", 9.6),
    ] {
        let (c, mut s) = ds_character(character);
        for _ in 0..70 {
            s.step(&c, &[1., 0., 0., 0., 0.]);
        }
        assert!(
            (s.velocity.x - speed).abs() < 0.05,
            "{character}: {:?}",
            s.velocity
        );
    }
    // Only Luigi's back flip ends in a spin, which falls no faster than twelve units a control.
    for (character, spins) in [("mario", false), ("luigi", true)] {
        let (c, mut s) = ds_character(character);
        for _ in 0..4 {
            s.step(&c, &[0., 0., 0., 1., 0.]);
        }
        s.step(&c, &[0., 0., 1., 1., 0.]);
        assert!(!s.grounded);
        let mut slowest: f32 = 0.0;
        while !s.grounded {
            s.step(&c, &[0.; 5]);
            slowest = slowest.min(s.velocity.y);
        }
        assert_eq!(slowest > -3.7, spins, "{character}: {slowest}");
    }
    // Holding jump on the way down, Yoshi alone flutters back up.
    for (character, flutters) in [("mario", false), ("yoshi", true)] {
        let (c, mut s) = ds_character(character);
        s.step(&c, &[0., 0., 1., 0., 0.]);
        let (mut fell, mut climbed) = (false, false);
        while !s.grounded {
            s.step(&c, &[0., 0., 1., 0., 0.]);
            fell |= s.velocity.y < -2.0;
            climbed |= fell && s.velocity.y > 0.5;
        }
        assert_eq!(climbed, flutters, "{character}");
    }
}

/// The DS movement on a long ramp of 19.4 degrees falling towards +x, given a floor class.
fn ds_ramp(class: Option<u8>) -> CompiledLevel {
    let mut level = fixture();
    level["player_physics"]["ds_motion"] = json!(true);
    level["spawn"]["position"] = json!([-60, 21.7, 0]);
    level["platforms"][0]["position"] = json!([0, -60, 0]);
    level["meshes"] = json!([{"id":"ramp",
        "vertices":[[-100,35.26,-20],[100,-35.26,-20],[100,-35.26,20],[-100,35.26,20]],
        "triangles":[[0,2,1],[0,3,2]],"surfaces":["RAMP","RAMP"]}]);
    if let Some(class) = class {
        level["ds_floor_classes"] = json!({"RAMP": class});
    }
    compile(level)
}

/// How high Mario's centre is above the plane of `ds_ramp`.
fn above_ramp(s: &State) -> f32 {
    s.position.y + 0.3526 * s.position.x
}

#[test]
fn ported_ds_movement_runs_faster_down_a_slope_of_a_class_that_pulls_and_stays_on_it() {
    let mut speeds = vec![];
    for class in [None, Some(3)] {
        let c = ds_ramp(class);
        let mut s = State::new(&c, 0);
        for _ in 0..30 {
            s.step(&c, &[0.; 5]);
        }
        assert!(s.grounded, "{:?}", s.position);
        let rest = above_ramp(&s);
        for _ in 0..60 {
            s.step(&c, &[1., 0., 0., 0., 0.]);
            assert!(s.grounded, "running down: {:?}", s.position);
            assert!((above_ramp(&s) - rest).abs() < 0.03, "{:?}", s.position);
        }
        // The velocity lies along the ramp.
        assert!(
            (s.velocity.y + 0.3526 * s.velocity.x).abs() < 0.05,
            "{:?}",
            s.velocity
        );
        speeds.push(s.velocity.x);
    }
    // 36 units a control, shortened by the upward part of the normal.
    assert!((speeds[0] - 10.8 * 0.9433).abs() < 0.05, "{speeds:?}");
    assert!(speeds[1] > speeds[0] + 0.5, "{speeds:?}");
}

#[test]
fn ported_ds_movement_slides_from_standing_down_a_slippery_slope() {
    let c = ds_ramp(Some(4));
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    let start = s.position.x;
    let earlier = s.velocity.x;
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
        assert!(s.grounded, "sliding: {:?}", s.position);
    }
    assert!(
        s.position.x > start + 1.0 && s.velocity.x > earlier + 1.0,
        "{:?} {:?}",
        s.position,
        s.velocity
    );
    assert!(
        (s.velocity.y + 0.3526 * s.velocity.x).abs() < 0.05,
        "{:?}",
        s.velocity
    );
}

#[test]
fn ported_ds_movement_stands_still_on_a_slope_without_a_class() {
    let c = ds_ramp(None);
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    let start = s.position;
    for _ in 0..60 {
        s.step(&c, &[0.; 5]);
    }
    assert!(
        s.grounded && s.position.distance(start) < 0.01,
        "{:?} {start:?}",
        s.position
    );
}

#[test]
fn ds_floor_classes_need_the_ds_profile() {
    let mut level = fixture();
    level["ds_floor_classes"] = json!({"RAMP": 6});
    assert!(CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").is_err());
}

/// The DS movement on the flat floor with a tall wall across it at x = 15.5.
fn ds_wall() -> CompiledLevel {
    let mut level = fixture();
    level["player_physics"]["ds_motion"] = json!(true);
    level["platforms"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"wall","position":[16,6,0],"size":[1,12,40]}));
    compile(level)
}

/// Runs at the wall and presses A (and crouch before it for a long jump) from `from` on.
fn run_at_wall(c: &CompiledLevel, from: f32, crouch: bool) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..30 {
        s.step(c, &[0.; 5]);
    }
    while s.position.x < from {
        s.step(c, &[1., 0., 0., 0., 0.]);
    }
    if crouch {
        s.step(c, &[1., 0., 0., 1., 0.]);
        s.step(c, &[1., 0., 1., 1., 0.]);
    } else {
        s.step(c, &[1., 0., 1., 0., 0.]);
    }
    assert!(!s.grounded);
    s
}

#[test]
fn ported_ds_movement_slides_down_a_wall_and_jumps_back_off_it() {
    let c = ds_wall();
    let mut s = run_at_wall(&c, 9.0, false);
    // Falling against the wall, he stops dead and slides straight down it.
    let mut sliding = 0;
    while sliding < 3 {
        s.step(&c, &[1., 0., 1., 0., 0.]);
        assert!(!s.grounded, "landed without sliding: {:?}", s.position);
        if s.velocity.y < 0.0 && s.velocity.x.abs() < 0.01 {
            sliding += 1;
        }
    }
    s.step(&c, &[1., 0., 0., 0., 0.]);
    s.step(&c, &[1., 0., 1., 0., 0.]);
    // 24 units a control away from the wall and 58 upward on the first one.
    assert!((s.velocity.x + 7.2).abs() < 0.05, "{:?}", s.velocity);
    assert!((s.velocity.y - 17.4).abs() < 0.05, "{:?}", s.velocity);
}

#[test]
fn ported_ds_movement_leans_on_a_wall_it_walks_into() {
    let c = ds_wall();
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    for _ in 0..90 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let held = s.position;
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
        assert!(
            s.grounded && s.position.distance(held) < 0.05,
            "{held} {}",
            s.position
        );
    }
    // Pushed at a slant he edges along it at six units a control.
    for _ in 0..20 {
        s.step(&c, &[0.7, 0.7, 0., 0., 0.]);
    }
    assert!((s.velocity.z.abs() - 1.8).abs() < 0.05, "{:?}", s.velocity);
}

#[test]
fn ported_ds_movement_is_knocked_back_by_a_wall_in_a_long_jump() {
    let c = ds_wall();
    let mut s = run_at_wall(&c, 11.0, true);
    let mut knocked = false;
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
        knocked |= s.velocity.x < -2.5;
    }
    assert!(knocked, "{:?} {:?}", s.position, s.velocity);
    assert_eq!(s.health, 8);
    // He slides to a stop, gets up and walks again.
    for _ in 0..90 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded && s.velocity.length() < 0.01, "{:?}", s.velocity);
}

#[test]
fn long_jump_preserves_forward_momentum_and_uses_its_lower_gravity() {
    let c = compile(fixture());
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let start = s.position.x;
    s.step(&c, &[1., 0., 1., 1., 0.]);
    let mut clone = s.clone();
    for _ in 0..40 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
        clone.step(&c, &[1., 0., 0., 0., 0.]);
        if s.grounded {
            break;
        }
    }
    assert!(s.grounded && s.position.x - start > 13., "{:?}", s.position);
    assert_eq!(s.json(&c), clone.json(&c));
}

#[test]
fn long_jump_response_drives_steering_and_gravity_at_control_boundaries() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["long_jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 14.4, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..30 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let start = state.position;
    state.step(&c, &[1., 0., 1., 1., 0.]);
    assert!(!state.grounded);
    assert!((state.position.y - start.y - 0.3).abs() < 1e-5);
    assert!((state.velocity.y - 8.4).abs() < 1e-5);
    let takeoff_speed = state.velocity.x;
    let mut clone = state.clone();
    for flight in [&mut state, &mut clone] {
        flight.step(&c, &[0., 0.8, 0., 0., 0.]);
        assert!((flight.velocity.z - 1.92).abs() < 1e-5);
        assert!((flight.velocity.x - (takeoff_speed - 0.105)).abs() < 1e-5);
        flight.step(&c, &[0.; 5]);
        assert!(flight.velocity.z.abs() < 1e-5);
        assert!((flight.velocity.x - (takeoff_speed - 0.21)).abs() < 1e-5);
    }
    assert_eq!(state.json(&c), clone.json(&c));
    let mut flight_controls = 3;
    while !state.grounded && flight_controls < 40 {
        state.step(&c, &[0.; 5]);
        flight_controls += 1;
    }
    assert!(state.grounded && state.velocity.y.abs() < 1e-5);
    assert_eq!(flight_controls, 31);
}

#[test]
fn backflip_response_keeps_the_same_flight_when_jump_is_released() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["backflip_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 18.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    let c = compile(level);
    let mut tap = State::new(&c, 0);
    for _ in 0..8 {
        tap.step(&c, &[0.; 5]);
    }
    let floor = tap.position.y;
    tap.step(&c, &[0., 0., 1., 1., 0.]);
    assert!((tap.position.y - floor - 0.62).abs() < 1e-5);
    assert!((tap.velocity.z + 4.695).abs() < 1e-5);
    let mut held = tap.clone();
    let mut apex = tap.position.y;
    let mut controls = 1;
    while !tap.grounded && controls < 40 {
        tap.step(&c, &[0.; 5]);
        held.step(&c, &[0., 0., 1., 0., 0.]);
        assert_eq!(tap.position, held.position);
        assert_eq!(tap.velocity, held.velocity);
        apex = apex.max(tap.position.y);
        controls += 1;
    }
    assert!((apex - floor - 5.12).abs() < 1e-5);
    assert_eq!(controls, 32);
    assert!(tap.grounded && held.grounded);
}

/// Reference values from libsm64: 0.965 m and 2.420 m standing, 5.120 m side flip.
#[test]
fn jump_response_reproduces_the_reference_release_rise_and_air_drag() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["sideflip_speed"] = json!(18.6);
    level["player_physics"]["sideflip_horizontal"] = json!(2.4);
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
        "reverse_limit_deceleration": 18.0,
    });
    let c = compile(level);
    let mut rest = State::new(&c, 0);
    for _ in 0..8 {
        rest.step(&c, &[0.; 5]);
    }
    let floor = rest.position.y;
    for (held, rise, landing) in [(1, 0.965, 12), (30, 2.420, 22)] {
        let mut state = rest.clone();
        let (mut apex, mut controls) = (floor, 0);
        while controls == 0 || !state.grounded && controls < 40 {
            let jump = if controls < held { 1. } else { 0. };
            state.step(&c, &[0., 0., jump, 0., 0.]);
            apex = apex.max(state.position.y);
            controls += 1;
        }
        assert!(
            (apex - floor - rise).abs() < 1e-3,
            "{held}: {}",
            apex - floor
        );
        assert_eq!(controls, landing, "{held}");
    }
    // Backwards flight beyond 4.8 m/s loses twice the forward excess drag.
    let mut state = rest.clone();
    state.step(&c, &[0., 0., 1., 0., 0.]);
    let heading = state.facing;
    let stick = [-heading.x, -heading.z, 1., 0., 0.];
    for _ in 0..19 {
        if state.velocity.dot(heading) + 0.105 - 0.45 < -4.8 {
            break;
        }
        state.step(&c, &stick);
    }
    assert!(!state.grounded);
    let old = state.velocity.dot(heading);
    state.step(&c, &stick);
    let new = state.velocity.dot(heading);
    assert!(old + 0.105 - 0.45 < -4.8, "{old}");
    assert!(
        (new - old - (0.105 - 0.45 + 0.6)).abs() < 1e-4,
        "{old} -> {new}"
    );

    // A side flip turns toward the stick and keeps its rise after release.
    let mut state = rest.clone();
    for _ in 0..20 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    state.step(&c, &[-1., 0., 0., 0., 0.]);
    let floor = state.position.y;
    state.step(&c, &[-1., 0., 1., 0., 0.]);
    assert!(state.facing.x < -0.99, "{:?}", state.facing);
    let mut clone = state.clone();
    let mut apex = state.position.y;
    for _ in 0..40 {
        state.step(&c, &[-1., 0., 0., 0., 0.]);
        clone.step(&c, &[-1., 0., 1., 0., 0.]);
        assert_eq!(state.position, clone.position);
        apex = apex.max(state.position.y);
        if state.grounded {
            break;
        }
    }
    assert!((apex - floor - 5.12).abs() < 1e-3, "{}", apex - floor);
}

/// The windows measured in libsm64: A on the reversing control still jumps normally,
/// the side flip then lasts through the 18th control of the turnaround animation, and
/// after a landing the turnaround waits for the fourth control.
#[test]
fn side_flip_needs_a_turnaround_with_the_jump_response() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["sideflip_speed"] = json!(18.6);
    level["player_physics"]["sideflip_horizontal"] = json!(2.4);
    let without = compile(level.clone());
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
        "reverse_limit_deceleration": 18.0,
    });
    let c = compile(level);
    // A side flip leaves its launch control rising at 18.6 - 36 / 30 m/s.
    let flips = |c: &CompiledLevel, start: &State, stick: [f32; 2], wait: usize| {
        let mut state = start.clone();
        for _ in 0..wait {
            state.step(c, &[stick[0], stick[1], 0., 0., 0.]);
        }
        state.step(c, &[stick[0], stick[1], 1., 0., 0.]);
        (state.velocity.y - 17.4).abs() < 1e-3
    };
    let run = |c: &CompiledLevel, controls: usize| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &[0.; 5]);
        }
        for _ in 0..controls {
            state.step(c, &[1., 0., 0., 0., 0.]);
        }
        state
    };
    let running = run(&c, 30);
    assert!(!flips(&c, &running, [-1., 0.], 0));
    for wait in [1, 4, 12, 20] {
        assert!(flips(&c, &running, [-1., 0.], wait), "{wait}");
    }
    assert!(!flips(&c, &running, [-1., 0.], 21));
    // 105 degrees from the heading turns around; 95 degrees does not.
    assert!(flips(&c, &running, [-0.2588, 0.9659], 2));
    assert!(!flips(&c, &running, [-0.0872, 0.9962], 2));
    // Standing still has no turnaround.
    let rest = run(&c, 0);
    assert!(!flips(&c, &rest, [-1., 0.], 3));
    // The previous rule is unchanged without the option.
    assert!(flips(&without, &run(&without, 30), [-1., 0.], 0));

    // Reverse just after touching down: A stays a combo jump until the fifth control.
    let mut landed = running.clone();
    landed.step(&c, &[1., 0., 1., 0., 0.]);
    for _ in 0..60 {
        if landed.grounded {
            break;
        }
        landed.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(landed.grounded);
    assert!(!flips(&c, &landed, [-1., 0.], 3));
    assert!(flips(&c, &landed, [-1., 0.], 4));
}

/// libsm64's turnaround: 1.2 m/s of skid per control along the old heading, then
/// 8 units/frame and one walking update toward the stick, and 11.25 degrees of turn
/// per control, always the same way when the stick is exactly opposite.
#[test]
fn turnaround_motion_skids_leaves_at_the_source_speed_and_turns_one_way() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    let without = compile(level.clone());
    level["player_physics"]["n64_turnaround_motion"] = json!(true);
    let c = compile(level.clone());
    let run = |c: &CompiledLevel| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &[0.; 5]);
        }
        for _ in 0..30 {
            state.step(c, &[1., 0., 0., 0., 0.]);
        }
        state
    };
    // 135 degrees: the previous controller steers, the source skids straight on.
    let stick = [
        -std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
        0.,
        0.,
        0.,
    ];
    let (mut steering, mut state) = (run(&without), run(&c));
    let mut speed = state.velocity.x;
    steering.step(&without, &stick);
    assert!(steering.velocity.z.abs() > 0.1, "{:?}", steering.velocity);
    while speed > 1.2 {
        state.step(&c, &stick);
        speed -= 1.2;
        assert!(
            (state.velocity.x - speed).abs() < 1e-4,
            "{:?}",
            state.velocity
        );
        assert!(state.velocity.z.abs() < 1e-4);
    }
    state.step(&c, &stick);
    let planar = Vec3::new(state.velocity.x, 0., state.velocity.z);
    assert!(
        (planar.length() - (2.4 + 0.33 - 2.4 / 43.0)).abs() < 1e-4,
        "{planar}"
    );
    assert!((planar.normalize() - Vec3::new(stick[0], 0., stick[1])).length() < 1e-4);

    // Stick back to exactly the opposite of the new heading during the closing turn.
    let mut turned = run(&c);
    let back = [-1., 0., 0., 0., 0.];
    for _ in 0..12 {
        if turned.velocity.x < 0. {
            break;
        }
        turned.step(&c, &back);
    }
    assert!(turned.velocity.x < 0. && turned.velocity.z.abs() < 1e-5);
    turned.step(&c, &[1., 0., 0., 0., 0.]);
    let angle = turned.velocity.z.atan2(turned.velocity.x);
    let expected = -std::f32::consts::PI + std::f32::consts::PI / 16.0;
    assert!((angle - expected).abs() < 1e-3, "{angle}");

    for missing in ["jump_response", "ground_response"] {
        let mut incomplete = level.clone();
        incomplete["player_physics"]
            .as_object_mut()
            .unwrap()
            .remove(missing);
        assert!(serde_json::from_value::<Level>(incomplete)
            .unwrap()
            .validate()
            .is_err());
    }
}

/// `perform_air_step` stops at the quarter step that lands, so the landing control
/// moves one to four quarters of its velocity and keeps that velocity.
#[test]
fn touchdown_stop_ends_the_landing_control_at_the_substep_that_lands() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    // The ground response only changes speed at control boundaries.
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    let full = compile(level.clone());
    level["player_physics"]["n64_touchdown_stop"] = json!(true);
    let stopping = compile(level.clone());
    let mut shortened = 0;
    for held in 1..=8 {
        let (mut a, mut b) = (State::new(&full, 0), State::new(&stopping, 0));
        for control in 0..80 {
            let jump = if (30..30 + held).contains(&control) {
                1.
            } else {
                0.
            };
            let before = a.position;
            assert_eq!(a.position, b.position, "{held} {control}");
            a.step(&full, &[1., 0., jump, 0., 0.]);
            b.step(&stopping, &[1., 0., jump, 0., 0.]);
            if control > 30 && a.grounded {
                assert!(b.grounded);
                assert!((a.position.y - b.position.y).abs() < 1e-3);
                assert!((a.velocity.x - b.velocity.x).abs() < 1e-5);
                let quarter = a.velocity.x / 120.0;
                let moved = (b.position.x - before.x) / quarter;
                assert!(
                    (moved - moved.round()).abs() < 0.02 && (1.0..=4.0).contains(&moved.round()),
                    "{held}: {moved}"
                );
                assert!((a.position.x - before.x - 4.0 * quarter).abs() < 1e-3);
                shortened += usize::from(moved.round() < 4.0);
                break;
            }
        }
    }
    assert!(shortened >= 4, "{shortened}");
    level["player_physics"]
        .as_object_mut()
        .unwrap()
        .remove("jump_response");
    assert!(serde_json::from_value::<Level>(level)
        .unwrap()
        .validate()
        .is_err());
}

/// The landing actions after a calibrated jump: only the forward speed survives, a
/// released stick brakes then stops on the fourth control, and the stop walks round
/// from the old heading for thirteen more.
#[test]
fn landing_recovery_keeps_forward_speed_brakes_stops_and_walks_round() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    level["player_physics"]["n64_turnaround_motion"] = json!(true);
    level["player_physics"]["n64_landing_recovery"] = json!(true);
    let c = compile(level.clone());
    // Run along +x, jump, and hold `air` until the touchdown control.
    let landed = |air: [f32; 2]| {
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        for _ in 0..30 {
            state.step(&c, &[1., 0., 0., 0., 0.]);
        }
        state.step(&c, &[1., 0., 1., 0., 0.]);
        for _ in 0..60 {
            if state.grounded {
                break;
            }
            state.step(&c, &[air[0], air[1], 0., 0., 0.]);
        }
        assert!(state.grounded);
        state
    };
    let planar = |state: &State| Vec3::new(state.velocity.x, 0., state.velocity.z);
    let walk_from_stop = 2.4 + 0.33 - 2.4 / 43.0;
    let turn = std::f32::consts::PI / 16.0;

    // A sideways flight lands moving forwards only, then loses 2% per control.
    let mut side = landed([0.8, 0.8]);
    let touchdown = planar(&side);
    assert!(touchdown.z > 0.5, "{touchdown}");
    side.step(&c, &[0., 1., 0., 0., 0.]);
    assert!(
        (planar(&side) - Vec3::X * touchdown.x).length() < 1e-4,
        "{}",
        planar(&side)
    );
    for expected in [0.98, 0.98 * 0.98] {
        side.step(&c, &[0., 1., 0., 0., 0.]);
        assert!((planar(&side) - Vec3::X * touchdown.x * expected).length() < 1e-4);
    }
    // The fourth control walks, turning 11.25 degrees toward the stick.
    side.step(&c, &[0., 1., 0., 0., 0.]);
    assert!((planar(&side).z.atan2(planar(&side).x) - turn).abs() < 1e-3);

    // A released stick brakes by 1.2 m/s, stops on the fourth control, and a push in
    // the stop walks round from the old heading; later it starts toward the stick.
    let released = landed([0., 0.]);
    let mut speed = released.velocity.x;
    assert!((4.8..6.0).contains(&speed), "{speed}");
    let mut state = released.clone();
    for _ in 0..3 {
        state.step(&c, &[0.; 5]);
        // It brakes once, then keeps the speed it has below 4.8 m/s.
        if speed >= 4.8 {
            speed -= 1.2;
        }
        assert!(
            (planar(&state) - Vec3::X * speed).length() < 1e-4,
            "{}",
            planar(&state)
        );
    }
    state.step(&c, &[0.; 5]);
    assert!(planar(&state).length() < 1e-5, "{}", planar(&state));
    for (wait, round) in [(0, true), (12, true), (13, false)] {
        let mut pushed = state.clone();
        for _ in 0..wait {
            pushed.step(&c, &[0.; 5]);
        }
        pushed.step(&c, &[0., 1., 0., 0., 0.]);
        let velocity = planar(&pushed);
        if round {
            assert!(
                (velocity.length() - walk_from_stop).abs() < 1e-4,
                "{wait}: {velocity}"
            );
            assert!(
                (velocity.z.atan2(velocity.x) - turn).abs() < 1e-3,
                "{wait}: {velocity}"
            );
        } else {
            assert!(
                velocity.x.abs() < 1e-3 && velocity.z > 0.5,
                "{wait}: {velocity}"
            );
        }
    }

    level["player_physics"]
        .as_object_mut()
        .unwrap()
        .remove("n64_turnaround_motion");
    assert!(serde_json::from_value::<Level>(level)
        .unwrap()
        .validate()
        .is_err());
}

/// `act_long_jump_land` keeps six controls and reads A only with Z; after its stop
/// Mario still walks round for fourteen, then stands up for ten that ignore the stick.
#[test]
fn long_jump_landing_ignores_a_without_z_and_stands_up_after_its_stop() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    let flight = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 14.4, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["long_jump_response"] = flight.clone();
    let mut ordinary = flight;
    ordinary["forward_threshold"] = json!(9.6);
    level["player_physics"]["jump_response"] = ordinary;
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    level["player_physics"]["n64_turnaround_motion"] = json!(true);
    level["player_physics"]["n64_landing_recovery"] = json!(true);
    let c = compile(level);
    // Long jump along +x and hold `air` until the touchdown control.
    let landed = |air: [f32; 2]| {
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        for _ in 0..20 {
            state.step(&c, &[1., 0., 0., 0., 0.]);
        }
        state.step(&c, &[1., 0., 0., 1., 0.]);
        state.step(&c, &[1., 0., 1., 1., 0.]);
        for _ in 0..60 {
            if state.grounded {
                break;
            }
            state.step(&c, &[air[0], air[1], 0., 0., 0.]);
        }
        assert!(state.grounded);
        state
    };
    let planar = |state: &State| Vec3::new(state.velocity.x, 0., state.velocity.z);

    // A without Z does nothing for six controls, then jumps.
    let forward = landed([1., 0.]);
    for wait in 0..8 {
        let mut state = forward.clone();
        for _ in 0..wait {
            state.step(&c, &[1., 0., 0., 0., 0.]);
        }
        state.step(&c, &[1., 0., 1., 0., 0.]);
        assert_eq!(state.grounded, wait < 6, "{wait}: {:?}", state.velocity);
    }
    // With Z it long jumps again.
    let mut again = forward.clone();
    again.step(&c, &[1., 0., 1., 1., 0.]);
    assert!(
        !again.grounded && again.velocity.x > 12.0,
        "{:?}",
        again.velocity
    );

    // A released stick brakes five times and stops on the sixth control.
    let mut state = landed([0., 0.]);
    let mut speed = state.velocity.x;
    assert!(speed > 4.8, "{speed}");
    for _ in 0..5 {
        state.step(&c, &[0.; 5]);
        if speed >= 4.8 {
            speed -= 1.2;
        }
        assert!(
            (planar(&state) - Vec3::X * speed).length() < 1e-4,
            "{}",
            planar(&state)
        );
    }
    state.step(&c, &[0.; 5]);
    assert!(planar(&state).length() < 1e-5);
    // Pushes up to the 19th control walk round, the next ten are ignored, and the
    // 30th starts toward the stick.
    let push = [0., 1., 0., 0., 0.];
    let turn = std::f32::consts::PI / 16.0;
    for (control, outcome) in [(19, "round"), (20, "still"), (29, "still"), (30, "stick")] {
        let mut pushed = state.clone();
        for _ in 7..control {
            pushed.step(&c, &[0.; 5]);
        }
        pushed.step(&c, &push);
        let velocity = planar(&pushed);
        match outcome {
            "round" => assert!(
                (velocity.z.atan2(velocity.x) - turn).abs() < 1e-3,
                "{velocity}"
            ),
            "still" => assert!(velocity.length() < 1e-5, "{control}: {velocity}"),
            _ => assert!(velocity.x.abs() < 1e-3 && velocity.z > 0.5, "{velocity}"),
        }
    }
}

/// `act_walking` and its exits: the speed swings around 32 units/frame, a release
/// brakes or decelerates, a restart starts at 2.4 m/s from the old heading until the
/// braked stop ends, and pushing a wall holds Mario to 6 units/frame.
#[test]
fn source_walking_swings_at_top_speed_brakes_and_restarts_from_the_old_heading() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    level["player_physics"]["n64_turnaround_motion"] = json!(true);
    level["player_physics"]["n64_landing_recovery"] = json!(true);
    level["player_physics"]["n64_walking"] = json!(true);
    level["platforms"].as_array_mut().unwrap().push(json!({
        "id": "wall", "position": [40.25, 3, 0], "size": [0.5, 6, 40]
    }));
    let c = compile(level.clone());
    let planar = |state: &State| Vec3::new(state.velocity.x, 0., state.velocity.z);
    let forward = [1., 0., 0., 0., 0.];
    let side = [0., 1., 0., 0., 0.];
    let turn = std::f32::consts::PI / 16.0;
    let first_walk = 2.4 + 0.33 - 2.4 / 43.0;
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    // From standing, the first control walks at 8 units/frame plus one update.
    state.step(&c, &forward);
    assert!(
        (state.velocity.x - first_walk).abs() < 1e-4,
        "{}",
        state.velocity.x
    );
    let running = {
        let mut run = state.clone();
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for control in 0..70 {
            let before = run.velocity.x;
            run.step(&c, &forward);
            if control >= 40 {
                let expected = if before <= 9.6 {
                    before + 0.33 - before / 43.0
                } else {
                    before - 0.3
                };
                assert!(
                    (run.velocity.x - expected).abs() < 1e-4,
                    "{before} {}",
                    run.velocity.x
                );
                low = low.min(run.velocity.x);
                high = high.max(run.velocity.x);
            }
        }
        assert!(low < 9.4 && high > 9.65, "{low} {high}");
        run
    };

    // Braking takes 1.2 m/s per control; a push restarts from the old heading for the
    // next 17 controls and toward the stick afterwards.
    let mut braking = running.clone();
    let mut speed = braking.velocity.x;
    let mut braked = 0;
    while speed - 1.2 > 0.001 {
        braking.step(&c, &[0.; 5]);
        speed -= 1.2;
        braked += 1;
        assert!(
            (braking.velocity.x - speed).abs() < 1e-3,
            "{}",
            braking.velocity.x
        );
    }
    braking.step(&c, &[0.; 5]);
    assert!(braked >= 6 && planar(&braking).length() < 1e-5);
    for (wait, old_heading) in [(0, true), (16, true), (17, false)] {
        let mut pushed = braking.clone();
        for _ in 0..wait {
            pushed.step(&c, &[0.; 5]);
        }
        pushed.step(&c, &side);
        let velocity = planar(&pushed);
        assert!(
            (velocity.length() - first_walk).abs() < 1e-3,
            "{wait}: {velocity}"
        );
        let angle = velocity.z.atan2(velocity.x);
        let expected = if old_heading {
            turn
        } else {
            std::f32::consts::FRAC_PI_2
        };
        assert!((angle - expected).abs() < 1e-3, "{wait}: {angle}");
    }

    // A slow release only decelerates, and the restart keeps the old heading.
    let mut slow = state.clone();
    let mut speed = slow.velocity.x;
    for _ in 0..3 {
        slow.step(&c, &[0.; 5]);
        speed -= 0.3;
        assert!(
            (slow.velocity.x - speed).abs() < 1e-4,
            "{}",
            slow.velocity.x
        );
    }
    slow.step(&c, &side);
    assert!((planar(&slow).z.atan2(planar(&slow).x) - turn).abs() < 1e-3);

    // Pushing into the wall holds the walking speed near 6 units/frame.
    let mut pushing = running;
    for _ in 0..200 {
        pushing.step(&c, &forward);
    }
    assert!(
        pushing.position.x < 40.0 && pushing.velocity.x.abs() < 2.4,
        "{:?} {:?}",
        pushing.position,
        pushing.velocity
    );
    pushing.step(&c, &[-1., 0., 0., 0., 0.]);
    assert!(planar(&pushing).length() < 3.0, "{}", planar(&pushing));

    level["player_physics"]
        .as_object_mut()
        .unwrap()
        .remove("n64_landing_recovery");
    assert!(serde_json::from_value::<Level>(level)
        .unwrap()
        .validate()
        .is_err());
}

/// `act_crouch_slide`: 6% of the speed goes each control with the stick forward, A long
/// jumps only on the first 16 controls, and a slide that stops with Z released takes
/// nine more controls to stand up.
#[test]
fn crouch_slide_slows_long_jumps_early_and_stands_up_after_stopping() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    let flight = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 14.4, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["long_jump_response"] = flight.clone();
    let mut ordinary = flight;
    ordinary["forward_threshold"] = json!(9.6);
    level["player_physics"]["jump_response"] = ordinary;
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    for option in [
        "n64_turnaround_motion",
        "n64_landing_recovery",
        "n64_walking",
    ] {
        level["player_physics"][option] = json!(true);
    }
    let c = compile(level);
    let mut running = State::new(&c, 0);
    for _ in 0..8 {
        running.step(&c, &[0.; 5]);
    }
    for _ in 0..40 {
        running.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let slide = [1., 0., 0., 1., 0.];
    // Slide for `controls`, then press A on the next one with Z released.
    let slid = |controls: usize| {
        let mut state = running.clone();
        let mut speed = state.velocity.x;
        for _ in 0..controls {
            state.step(&c, &slide);
            speed *= 0.94;
            assert!(
                (state.velocity.x - speed).abs() < 1e-3,
                "{} {speed}",
                state.velocity.x
            );
        }
        state
    };
    for (controls, long) in [(1, true), (15, true), (16, false)] {
        let mut state = slid(controls);
        let before = state.velocity.x;
        assert!(before > 3.0, "{controls}: {before}");
        state.step(&c, &[1., 0., 1., 0., 0.]);
        assert!(!state.grounded);
        // A long jump multiplies the forward speed by 1.5; a jump keeps 80% of it.
        if long {
            assert!(
                state.velocity.x > before * 1.3,
                "{controls}: {before} {:?}",
                state.velocity
            );
        } else {
            assert!(
                state.velocity.x < before,
                "{controls}: {before} {:?}",
                state.velocity
            );
        }
    }

    // A and Z on the same walking control give an ordinary jump.
    let mut both = running.clone();
    both.step(&c, &[1., 0., 1., 1., 0.]);
    assert!(
        !both.grounded && both.velocity.x < running.velocity.x,
        "{:?}",
        both.velocity
    );

    // After a tap the slide goes on with Z released, stops, and ignores the stick while
    // Mario stands up.
    let mut state = running.clone();
    state.step(&c, &slide);
    let mut controls = 0;
    while Vec3::new(state.velocity.x, 0., state.velocity.z).length() > 1e-5 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
        controls += 1;
        assert!(controls < 60);
    }
    for control in 0..9 {
        state.step(&c, &[0., 1., 0., 0., 0.]);
        assert!(
            state.velocity.x.abs() < 1e-5 && state.velocity.z.abs() < 1e-5,
            "{control}"
        );
    }
    state.step(&c, &[0., 1., 0., 0., 0.]);
    assert!(
        state.velocity.z > 2.0 && state.velocity.x.abs() < 1e-3,
        "{:?}",
        state.velocity
    );

    // Held Z does not interrupt a turnaround.
    let mut turning = running.clone();
    let mut free = running.clone();
    for _ in 0..25 {
        turning.step(&c, &[-1., 0., 0., 0., 0.]);
        free.step(&c, &[-1., 0., 0., 0., 0.]);
        assert_eq!(turning.position, free.position);
    }
    let mut held = running;
    held.step(&c, &[-1., 0., 0., 0., 0.]);
    let mut released = held.clone();
    for _ in 0..12 {
        held.step(&c, &[-1., 0., 0., 1., 0.]);
        released.step(&c, &[-1., 0., 0., 0., 0.]);
        assert_eq!(held.position, released.position);
    }
}

#[test]
fn crouching_and_crawling_follow_the_source_actions() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    for option in [
        "n64_turnaround_motion",
        "n64_landing_recovery",
        "n64_walking",
    ] {
        level["player_physics"][option] = json!(true);
    }
    let c = compile(level);
    let mut standing = State::new(&c, 0);
    for _ in 0..8 {
        standing.step(&c, &[0.; 5]);
    }
    let horizontal = |state: &State| Vec3::new(state.velocity.x, 0., state.velocity.z).length();
    let hold = |state: &mut State, action: [f32; 5], controls: usize| {
        for control in 0..controls {
            state.step(&c, &action);
            assert!(
                state.grounded && horizontal(state) < 1e-5,
                "{control}: {:?}",
                state.velocity
            );
        }
    };
    let crouch = [0., 0., 0., 1., 0.];
    let creep = [1., 0., 0., 1., 0.];
    let creep_and_jump = [1., 0., 1., 1., 0.];

    // A on any crouched control backflips.
    for controls in [1, 12] {
        let mut state = standing.clone();
        hold(&mut state, crouch, controls);
        state.step(&c, &[0., 0., 1., 1., 0.]);
        assert!(!state.grounded && horizontal(&state) > 0.5, "{controls}");
    }

    // Starting to crawl lasts eight still controls and loses a press of A.
    let mut state = standing.clone();
    hold(&mut state, crouch, 10);
    hold(&mut state, creep, 3);
    hold(&mut state, creep_and_jump, 1);
    hold(&mut state, creep, 4);
    for _ in 0..40 {
        state.step(&c, &creep);
    }
    assert!(
        state.grounded && (0.5..1.2).contains(&state.velocity.x),
        "{:?}",
        state.velocity
    );
    // A while crawling is an ordinary jump, which keeps going forward.
    let mut jumped = state.clone();
    jumped.step(&c, &creep_and_jump);
    assert!(
        !jumped.grounded && jumped.velocity.x > 0.,
        "{:?}",
        jumped.velocity
    );
    // Stopping the crawl loses A too.
    hold(&mut state, crouch, 3);
    hold(&mut state, [0., 0., 1., 1., 0.], 1);
    hold(&mut state, crouch, 6);

    // A new press with the stick crawls without crouching first.
    let mut state = standing.clone();
    hold(&mut state, creep, 8);
    state.step(&c, &creep);
    assert!(state.velocity.x > 0.1, "{:?}", state.velocity);

    // Releasing the stick on the control that presses Z still slides.
    let mut running = standing;
    for _ in 0..8 {
        running.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let before = running.velocity.x;
    assert!((2.4..4.8).contains(&before), "{before}");
    running.step(&c, &crouch);
    assert!(
        (running.velocity.x - before * 0.92).abs() < 1e-3,
        "{before} {:?}",
        running.velocity
    );
    // Released, the slide ends standing up, where A still backflips.
    let mut controls = 0;
    while horizontal(&running) > 1e-5 {
        running.step(&c, &[0.; 5]);
        controls += 1;
        assert!(controls < 60);
    }
    hold(&mut running, [0.; 5], 4);
    running.step(&c, &[0., 0., 1., 0., 0.]);
    assert!(
        !running.grounded && running.velocity.x < -0.5,
        "{:?}",
        running.velocity
    );
}

#[test]
fn walking_off_a_ledge_falls_as_the_source_does() {
    let ledge_level = |height: f32| {
        let mut level = fixture();
        level["physics_profile"] = json!("mario64");
        level["player_physics"]["jump_response"] = json!({
            "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
            "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
        });
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        });
        for option in [
            "n64_turnaround_motion",
            "n64_touchdown_stop",
            "n64_landing_recovery",
            "n64_walking",
        ] {
            level["player_physics"][option] = json!(true);
        }
        level["spawn"] = json!({"position": [0, height + 0.45, 0]});
        level["platforms"].as_array_mut().unwrap().push(json!({
            "id": "ledge", "position": [-3.5, height / 2., 0], "size": [13, height, 40],
        }));
        level
    };
    let ledge = |height: f32| compile(ledge_level(height));
    let run = [1., 0., 0., 0., 0.];
    let run_and_jump = [1., 0., 1., 0., 0.];
    let stand = |c: &CompiledLevel| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &[0.; 5]);
        }
        state
    };

    let c = ledge(3.);
    let mut state = stand(&c);
    let top = state.position.y;
    for _ in 0..40 {
        state.step(&c, &run);
        if !state.grounded {
            break;
        }
    }
    // The control that leaves the ledge neither drops nor takes gravity.
    assert!(
        !state.grounded && state.position.x > 3.,
        "{:?}",
        state.position
    );
    assert!((state.position.y - top).abs() < 1e-3 && state.velocity.y.abs() < 1e-5);
    // A is lost in the air, and gravity starts one control later.
    state.step(&c, &run_and_jump);
    assert!(
        (state.position.y - top).abs() < 1e-3,
        "{:?}",
        state.position
    );
    assert!(
        (state.velocity.y + 1.2).abs() < 1e-3,
        "{:?}",
        state.velocity
    );
    state.step(&c, &run);
    assert!(
        (top - state.position.y - 0.04).abs() < 1e-3,
        "{:?}",
        state.position
    );
    for _ in 0..40 {
        if state.grounded {
            break;
        }
        state.step(&c, &run);
    }
    assert!(state.grounded && (state.position.y - 0.45).abs() < 1e-3);
    // A during the landing gives a double jump; once walking again, a single one.
    let mut landing = state.clone();
    landing.step(&c, &run);
    landing.step(&c, &run_and_jump);
    assert!(landing.velocity.y > 16., "{:?}", landing.velocity);
    for _ in 0..4 {
        state.step(&c, &run);
    }
    state.step(&c, &run_and_jump);
    assert!(
        (12.0..15.).contains(&state.velocity.y),
        "{:?}",
        state.velocity
    );

    // A floor less than a metre down keeps the walk on the ground.
    let c = ledge(0.7);
    let mut state = stand(&c);
    for _ in 0..40 {
        state.step(&c, &run);
        assert!(
            state.grounded || state.velocity.y > -1.,
            "{:?}",
            state.velocity
        );
    }
    assert!(state.position.x > 4. && (state.position.y - 0.45).abs() < 1e-3);

    // A gentle ramp is not a step down: the floor under the walk keeps holding it.
    let mut level = ledge_level(3.);
    let rise = 10f32.to_radians().tan() * 20.;
    level["platforms"] = json!([
        {"id": "low", "position": [0, -20.5, 0], "size": [200, 1, 200]}]);
    level["meshes"] = json!([{"id": "ramp",
        "vertices": [[-4., rise, -8.], [-4., rise, 8.], [2., rise, -8.], [2., rise, 8.],
            [22., 0., -8.], [22., 0., 8.]],
        "triangles": [[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]]}]);
    level["spawn"] = json!({"position": [0, rise + 0.45, 0]});
    let c = compile(level);
    let mut state = stand(&c);
    for _ in 0..45 {
        state.step(&c, &run);
        let surface = rise - (state.position.x - 2.).clamp(0., 20.) * 10f32.to_radians().tan();
        assert!(
            state.position.y - surface > 0.43,
            "sank into the ramp at {:?}",
            state.position
        );
    }
    assert!(state.position.x > 6., "{:?}", state.position);
}

#[test]
fn walls_stop_bounce_and_kick_as_the_source_does() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    for name in ["jump_response", "long_jump_response"] {
        level["player_physics"][name] = json!({
            "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
            "forward_threshold": if name == "jump_response" { 9.6 } else { 14.4 },
            "reverse_threshold": 4.8, "lateral_speed": 3.0,
        });
    }
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    for option in [
        "n64_turnaround_motion",
        "n64_touchdown_stop",
        "n64_landing_recovery",
        "n64_walking",
    ] {
        level["player_physics"][option] = json!(true);
    }
    // A wall whose face stands 3.6 metres ahead, met high in a running jump.
    level["platforms"].as_array_mut().unwrap().push(json!({
        "id": "wall", "position": [3.85, 6, 0], "size": [0.5, 12, 40],
    }));
    let c = compile(level);
    let run = [1., 0., 0., 0., 0.];
    let jump = [1., 0., 1., 0., 0.];
    let mut start = State::new(&c, 0);
    for _ in 0..8 {
        start.step(&c, &[0.; 5]);
    }

    // Walking into the wall stops the centre half a metre short, pushing at 1.8 m/s.
    let mut walking = start.clone();
    for _ in 0..60 {
        walking.step(&c, &run);
    }
    assert!(
        (walking.position.x - 3.1).abs() < 1e-3 && (walking.velocity.x - 1.8).abs() < 1e-3,
        "{:?} {:?}",
        walking.position,
        walking.velocity
    );

    // A jump stops at the same distance, still moving into the wall.
    let mut flying = start.clone();
    for control in 0..60 {
        flying.step(
            &c,
            if control == 13 || control == 14 {
                &jump
            } else {
                &run
            },
        );
        if control > 14 && flying.position.x > 3.099 {
            break;
        }
    }
    assert!(
        !flying.grounded && (flying.position.x - 3.1).abs() < 1e-3 && flying.velocity.x > 4.8,
        "{:?} {:?}",
        flying.position,
        flying.velocity
    );
    // Without A, the next control bounces back at 2.4 m/s.
    let mut bounced = flying.clone();
    bounced.step(&c, &run);
    assert!(
        (bounced.velocity.x + 2.4).abs() < 1e-3,
        "{:?}",
        bounced.velocity
    );
    // A on that control kicks off the wall, and so does A on the four after it.
    for late in [0, 4] {
        let mut state = flying.clone();
        for _ in 0..late {
            state.step(&c, &run);
        }
        state.step(&c, &jump);
        assert!(
            state.velocity.y > 16. && state.velocity.x < -6.,
            "{late} {:?}",
            state.velocity
        );
    }
    let mut state = flying;
    for _ in 0..5 {
        state.step(&c, &run);
    }
    let falling = state.velocity.y;
    state.step(&c, &jump);
    assert!(state.velocity.y < falling, "{:?}", state.velocity);

    // Braking fast into the wall knocks Mario down; he ignores A while he lies there.
    let mut braking = start;
    for _ in 0..60 {
        braking.step(&c, &run);
        // The first braking control covers 16 cm and takes the centre to the wall.
        if braking.position.x > 2.96 {
            break;
        }
        assert!(braking.grounded);
    }
    assert!(braking.velocity.x > 6., "{:?}", braking.velocity);
    braking.step(&c, &[0.; 5]);
    assert!(braking.velocity.x < -4.8, "{:?}", braking.velocity);
    for _ in 0..29 {
        braking.step(&c, &jump);
        braking.step(&c, &run);
        if braking.velocity.x.abs() < 0.05 {
            break;
        }
        assert!(
            braking.grounded && braking.velocity.x < 0.,
            "{:?}",
            braking.velocity
        );
    }
}

#[test]
fn ground_pound_hangs_falls_and_stands_up_as_the_source_does() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    for name in ["jump_response", "long_jump_response"] {
        level["player_physics"][name] = json!({
            "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
            "forward_threshold": if name == "jump_response" { 9.6 } else { 14.4 },
            "reverse_threshold": 4.8, "lateral_speed": 3.0,
        });
    }
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    for option in [
        "n64_turnaround_motion",
        "n64_touchdown_stop",
        "n64_landing_recovery",
        "n64_walking",
    ] {
        level["player_physics"][option] = json!(true);
    }
    let c = compile(level);
    let neutral = [0.; 5];
    let jump = [0., 0., 1., 0., 0.];
    let pound = [0., 0., 0., 1., 0.];
    let run = [1., 0., 0., 0., 0.];
    let mut start = State::new(&c, 0);
    for _ in 0..8 {
        start.step(&c, &neutral);
    }

    // Out of a running jump it stops moving ahead, rises 1.1 m over ten controls and
    // hangs for five more before it falls from 15 m/s.
    let mut state = start.clone();
    for _ in 0..12 {
        state.step(&c, &run);
    }
    state.step(&c, &[1., 0., 1., 0., 0.]);
    state.step(&c, &run);
    let before = state.position;
    for control in 0..15 {
        state.step(&c, &if control == 0 { pound } else { run });
        assert!(
            (state.position.x - before.x).abs() < 1e-4 && (state.velocity.y + 15.).abs() < 1e-4,
            "{control}: {:?} {:?}",
            state.position,
            state.velocity
        );
    }
    assert!(
        (state.position.y - before.y - 1.1).abs() < 1e-3,
        "{:?}",
        state.position
    );
    let top = state.position.y;
    state.step(&c, &run);
    assert!(
        (top - state.position.y - 0.5).abs() < 1e-3,
        "{:?}",
        state.position
    );
    for _ in 0..40 {
        if state.grounded {
            break;
        }
        state.step(&c, &run);
    }
    // The impact ignores the stick and A for seven controls; A then jumps again.
    for _ in 0..7 {
        state.step(&c, &[1., 0., 1., 0., 0.]);
        state.step(&c, &run);
        if state.velocity.length() > 0.1 {
            break;
        }
    }
    assert!(state.grounded, "{:?}", state.velocity);
    let mut waiting = state.clone();
    for _ in 0..12 {
        waiting.step(&c, &neutral);
    }
    waiting.step(&c, &jump);
    assert!(waiting.velocity.y > 10., "{:?}", waiting.velocity);

    // A and crouch on one control from standing start the pound at once.
    let mut together = start.clone();
    let floor = together.position.y;
    together.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(
        (together.position.y - floor - 0.2).abs() < 1e-3
            && (together.velocity.y + 15.).abs() < 1e-4,
        "{:?} {:?}",
        together.position,
        together.velocity
    );

    // A long jump does not read a new crouch press.
    let mut long = start;
    for _ in 0..16 {
        long.step(&c, &run);
    }
    long.step(&c, &[1., 0., 0., 1., 0.]);
    long.step(&c, &[1., 0., 1., 1., 0.]);
    assert!(
        long.velocity.y > 5. && long.velocity.x > 6.,
        "{:?}",
        long.velocity
    );
    for _ in 0..3 {
        long.step(&c, &run);
    }
    long.step(&c, &[1., 0., 0., 1., 0.]);
    assert!(
        long.velocity.x > 6. && long.velocity.y > -15.,
        "{:?}",
        long.velocity
    );
}

#[test]
fn ledges_are_climbed_down_caught_hung_from_and_climbed_as_the_source_does() {
    let with_block = |center: [f32; 3], size: [f32; 3], spawn: f32| {
        let mut level = fixture();
        level["physics_profile"] = json!("mario64");
        for name in ["jump_response", "long_jump_response"] {
            level["player_physics"][name] = json!({
                "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
                "forward_threshold": if name == "jump_response" { 9.6 } else { 14.4 },
                "reverse_threshold": 4.8, "lateral_speed": 3.0,
            });
        }
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        });
        for option in [
            "n64_turnaround_motion",
            "n64_touchdown_stop",
            "n64_landing_recovery",
            "n64_walking",
        ] {
            level["player_physics"][option] = json!(true);
        }
        level["spawn"] = json!({"position": [0, spawn, 0]});
        level["platforms"].as_array_mut().unwrap().push(json!({
            "id": "block", "position": center, "size": size,
        }));
        compile(level)
    };
    let stand = |c: &CompiledLevel| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &[0.; 5]);
        }
        state
    };
    let neutral = [0.; 5];

    // Walking slowly off a 3 m drop whose edge is 1 m ahead climbs down to hang from it.
    let c = with_block([-4.5, 1.5, 0.], [11., 3., 40.], 3.45);
    let mut state = stand(&c);
    let top = state.position.y;
    for _ in 0..30 {
        state.step(&c, &[0.4, 0., 0., 0., 0.]);
    }
    assert!(
        (state.position.x - 0.9).abs() < 1e-3 && (state.position.y - top).abs() < 1e-3,
        "{:?}",
        state.position
    );
    for _ in 0..20 {
        state.step(&c, &neutral);
    }
    assert!(state.velocity.length() < 1e-4, "{:?}", state.velocity);
    // A climbs 14 cm onto the ledge after 17 controls.
    let mut climbing = state.clone();
    climbing.step(&c, &[0., 0., 1., 0., 0.]);
    for _ in 0..15 {
        climbing.step(&c, &neutral);
        assert!((climbing.position.x - 0.9).abs() < 1e-3);
    }
    climbing.step(&c, &neutral);
    assert!(
        (climbing.position.x - 0.76).abs() < 1e-3,
        "{:?}",
        climbing.position
    );
    // Crouch lets go: a soft bonk back and down.
    let mut falling = state;
    falling.step(&c, &[0., 0., 0., 1., 0.]);
    assert!(
        !falling.grounded && falling.position.x > 1.5 && falling.position.y < top - 0.9,
        "{:?}",
        falling.position
    );

    // A running jump into a 2.2 m block catches its edge and hangs on top of it.
    let c = with_block([10.6, 1.1, 0.], [14., 2.2, 40.], 0.45);
    let mut state = stand(&c);
    for control in 0..20 {
        let a = if control == 9 || control == 10 {
            1.
        } else {
            0.
        };
        state.step(&c, &[1., 0., a, 0., 0.]);
    }
    assert!(
        state.grounded && state.velocity.length() < 1e-4 && (state.position.y - 2.65).abs() < 1e-3,
        "{:?} {:?}",
        state.position,
        state.velocity
    );
    assert!(
        (state.position.x - 3.7).abs() < 0.02,
        "{:?}",
        state.position
    );
}

#[test]
fn hard_falls_hurt_squish_and_knock_down_as_the_source_does() {
    // A walk off the edge of a tower, 1.5 m ahead of the start.
    let tower = |height: f32| {
        let mut level = fixture();
        level["physics_profile"] = json!("mario64");
        for name in ["jump_response", "long_jump_response"] {
            level["player_physics"][name] = json!({
                "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
                "forward_threshold": if name == "jump_response" { 9.6 } else { 14.4 },
                "reverse_threshold": 4.8, "lateral_speed": 3.0,
            });
        }
        level["player_physics"]["backflip_response"] =
            level["player_physics"]["jump_response"].clone();
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        });
        for option in [
            "n64_turnaround_motion",
            "n64_touchdown_stop",
            "n64_landing_recovery",
            "n64_walking",
        ] {
            level["player_physics"][option] = json!(true);
        }
        level["spawn"] = json!({"position": [0, height + 0.45, 0]});
        level["platforms"].as_array_mut().unwrap().push(json!({
            "id": "tower", "position": [-4.5, height / 2.0, 0.0], "size": [12.0, height, 40.0],
        }));
        compile(level)
    };
    let neutral = [0.; 5];
    let land = |c: &CompiledLevel| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &neutral);
        }
        let top = state.position.y;
        for _ in 0..14 {
            state.step(c, &[1., 0., 0., 0., 0.]);
        }
        for _ in 0..90 {
            state.step(c, &neutral);
            if state.grounded && state.position.y < top - 5.0 {
                return state;
            }
        }
        panic!("never landed: {:?}", state.position);
    };

    // 11 m is not high enough to hurt; 14 m costs 2 and 32 m costs 4.
    assert_eq!(land(&tower(11.0)).health, 8);
    assert_eq!(land(&tower(32.0)).health, 4);
    let c = tower(14.0);
    let mut state = land(&c);
    assert_eq!(state.health, 6);
    // Squished, a standing jump rises half as fast and crouch is not read.
    for _ in 0..20 {
        state.step(&c, &[0., 0., 0., 1., 0.]);
    }
    state.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(
        (state.velocity.y - 5.1).abs() < 1e-3 && state.velocity.x.abs() < 1e-3,
        "{:?}",
        state.velocity
    );

    // A hard fall keeps him down: neither A nor the stick moves him up.
    let c = tower(32.0);
    let mut state = land(&c);
    let floor = state.position.y;
    for control in 0..75 {
        let a = if control % 10 < 2 { 1. } else { 0. };
        state.step(&c, &[-1., 0., a, 0., 0.]);
        assert!((state.position.y - floor).abs() < 1e-3);
        assert!(state.velocity.length() <= 9.6 + 1e-3);
    }
    for _ in 0..20 {
        state.step(&c, &neutral);
    }
    assert!(state.velocity.length() < 1e-3, "{:?}", state.velocity);

    // On a landing's stop, A with crouch held starts a plain jump, not a backflip.
    let c = tower(1.0);
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &neutral);
    }
    state.step(&c, &[0., 0., 1., 0., 0.]);
    state.step(&c, &[0., 0., 1., 0., 0.]);
    for _ in 0..40 {
        state.step(&c, &neutral);
        if state.grounded {
            break;
        }
    }
    for _ in 0..8 {
        state.step(&c, &[0., 0., 0., 1., 0.]);
    }
    state.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(
        !state.grounded && state.velocity.x.abs() < 1e-3 && state.velocity.y < 12.0,
        "{:?}",
        state.velocity
    );
}

#[test]
fn walking_at_triangle_edges_stands_on_the_floor_under_the_centre() {
    // A raised floor of two triangles whose edge, turned `degrees` from facing the
    // walk, passes `distance` metres from the start, with a side hanging from it.
    let raised = |height: f32, degrees: f32, distance: f32| {
        let mut level = fixture();
        level["physics_profile"] = json!("mario64");
        for name in ["jump_response", "long_jump_response"] {
            level["player_physics"][name] = json!({
                "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
                "forward_threshold": if name == "jump_response" { 9.6 } else { 14.4 },
                "reverse_threshold": 4.8, "lateral_speed": 3.0,
            });
        }
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        });
        for option in [
            "n64_turnaround_motion",
            "n64_touchdown_stop",
            "n64_landing_recovery",
            "n64_walking",
        ] {
            level["player_physics"][option] = json!(true);
        }
        let (sin, cos) = degrees.to_radians().sin_cos();
        let edge = |z: f32| (distance - z * sin) / cos;
        level["spawn"] = json!({"position": [0, height + 0.45, 0]});
        level["meshes"] = json!([{
            "id": "raised",
            "vertices": [
                [-14.0, height, -8.0], [-14.0, height, 8.0],
                [edge(-8.0), height, -8.0], [edge(8.0), height, 8.0],
                [edge(-8.0), 0.0, -8.0], [edge(8.0), 0.0, 8.0],
            ],
            "triangles": [[0, 3, 2], [0, 1, 3], [2, 5, 4], [2, 3, 5]],
        }]);
        compile(level)
    };
    let settle = |c: &CompiledLevel| {
        let mut state = State::new(c, 0);
        for _ in 0..8 {
            state.step(c, &[0.; 5]);
        }
        state
    };

    // Walking 1 cm inside an edge stays level and on the ground, across the diagonal
    // between the floor's two triangles near the end.
    let c = raised(3.0, 0.0, 0.01);
    let mut state = settle(&c);
    let top = state.position.y;
    for _ in 0..37 {
        state.step(&c, &[0., 1., 0., 0., 0.]);
        assert!(state.grounded && (state.position.y - top).abs() < 1e-3);
        assert!(state.position.x.abs() < 1e-3, "{:?}", state.position);
        assert!(
            state.velocity.x.abs() < 1e-3 && state.velocity.y.abs() < 1e-3,
            "{:?}",
            state.velocity
        );
    }

    // Walking off keeps the height on the control that leaves, then falls.
    let c = raised(3.0, 45.0, 1.5);
    let mut state = settle(&c);
    let mut left = false;
    for _ in 0..30 {
        let was = state.grounded;
        state.step(&c, &[1., 0., 0., 0., 0.]);
        assert!(state.position.y <= top + 1e-3, "{:?}", state.position);
        if was && !state.grounded {
            left = true;
            assert!((state.position.y - top).abs() < 1e-3);
            break;
        }
    }
    assert!(left);

    // A 30 cm step down stays a walk, and the side behind pushes Mario clear.
    let c = raised(0.3, -20.0, 1.1);
    let mut state = settle(&c);
    for _ in 0..30 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
        assert!(state.grounded, "{:?}", state.position);
    }
    assert!(
        (state.position.y - 0.45).abs() < 1e-3 && state.position.z < -0.05,
        "{:?}",
        state.position
    );
}

#[test]
fn long_jump_wall_rebound_applies_once_contact_has_resolved() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["platforms"].as_array_mut().unwrap().push(json!({
        "id":"wall", "position":[6.75,3,0], "size":[0.5,6,40]
    }));
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    level["player_physics"]["long_jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 14.4, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["air_wall_rebound"] = json!({
        "min_impact_speed":2.4,"full_impact_speed":8.0,"full_alignment":0.995,
        "full_speed":4.8,"glancing_speed":2.4
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    let forward = [1., 0., 0., 0., 0.];
    for _ in 0..10 {
        state.step(&c, &forward);
    }
    state.step(&c, &[1., 0., 0., 1., 0.]);
    state.step(&c, &[1., 0., 1., 1., 0.]);
    for _ in 0..20 {
        if state.velocity.x <= 1e-5 {
            break;
        }
        state.step(&c, &forward);
    }
    assert!(!state.grounded && state.velocity.x.abs() < 1e-5);
    let impact_velocity = state.velocity.y;
    let mut clone = state.clone();
    state.step(&c, &forward);
    clone.step(&c, &forward);
    assert_eq!(state.position, clone.position);
    assert!((state.velocity.x + 4.8).abs() < 1e-5);
    assert!((state.velocity.y - impact_velocity + 1.2).abs() < 1e-5);
}

#[test]
fn invalid_player_parameters_are_rejected_before_compilation() {
    for (key, value) in [
        ("run_speed", json!(-1)),
        ("jump_speeds", json!([12, 0, 20])),
        ("long_jump_gravity_scale", json!(0)),
    ] {
        let mut v = fixture();
        v["player_physics"][key] = value;
        assert!(serde_json::from_value::<Level>(v)
            .unwrap()
            .validate()
            .is_err());
    }
}

#[test]
fn n64_jump_cut_applies_after_the_release_control_moves_the_player() {
    let mut v = fixture();
    v["physics_profile"] = json!("mario64");
    v["player_physics"] = json!({"n64_jump_release": true});
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    let floor = s.position.y;
    s.step(&c, &[0., 0., 1., 0., 0.]);
    let before_release = s.clone();
    let mut held = before_release.clone();
    held.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0.; 5]);
    assert!((s.velocity.y - before_release.velocity.y / 4.0).abs() < 1e-5);
    assert!(
        (s.position.y - before_release.position.y - before_release.velocity.y / 30.0).abs() < 1e-5
    );
    assert!(held.velocity.y > s.velocity.y);
    let mut restored = before_release;
    restored.step(&c, &[0.; 5]);
    assert_eq!(s.json(&c), restored.json(&c));
    for _ in 0..60 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded && (s.position.y - floor).abs() < 0.001);
}

#[test]
fn ground_response_applies_once_per_control_and_keeps_the_selected_brake() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8,
        "turn_speed": 6.0,
    });
    let c = compile(level);
    let mut s = State::new(&c, 0);
    for _ in 0..8 {
        s.step(&c, &[0.; 5]);
    }
    let start = s.position;
    let full = [1., 0., 0., 0., 0.];
    s.step(&c, &full);
    assert!((s.velocity.x - 2.674).abs() < 1e-4);
    assert!((s.position.x - start.x - s.velocity.x / 30.0).abs() < 1e-4);
    for _ in 0..15 {
        s.step(&c, &full);
    }
    let pace = s.velocity.x;
    let mut turn = s.clone();
    turn.step(&c, &[0., 1., 0., 0., 0.]);
    assert!((turn.velocity.z.atan2(turn.velocity.x) - 0.2).abs() < 1e-4);
    let mut reverse = s.clone();
    reverse.step(&c, &[-1., 0., 0., 0., 0.]);
    assert!((reverse.velocity.x - (pace - 1.2)).abs() < 1e-4);
    for i in 1..=2 {
        s.step(&c, &[0.; 5]);
        assert!((s.velocity.x - (pace - i as f32 * 1.2)).abs() < 1e-4);
    }
    assert!(s.velocity.x < 4.8);
    let mut restored = s.clone();
    s.step(&c, &[0.; 5]);
    restored.step(&c, &[0.; 5]);
    assert!((s.velocity.x - (pace - 3.6)).abs() < 1e-4);
    assert_eq!(s.json(&c), restored.json(&c));
    for _ in 0..6 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.velocity.x, 0.0);
    s.step(&c, &[0.5, 0., 0., 0., 0.]);
    assert!((s.velocity.x - 2.4).abs() < 1e-4);
    s.step(&c, &[0.; 5]);
    assert!((s.velocity.x - 2.1).abs() < 1e-4);
}

#[test]
fn ground_activation_ramps_and_retains_one_release_control() {
    let mut level = fixture();
    level["physics_profile"] = json!("galaxy");
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 0, "drive": 15.6, "drag": 0.28,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8,
        "turn_speed": 6.0, "activation": {
            "delay": 0.061, "rise_time": 0.139, "release_controls": 1, "release_drag": 6.4,
        },
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    let start = state.position;
    let forward = [1., 0., 0., 0., 0.];
    state.step(&c, &forward);
    assert_eq!(state.position, start);
    state.step(&c, &forward);
    assert!(state.velocity.x > 0.0 && state.velocity.x < 0.01);
    for _ in 0..6 {
        state.step(&c, &forward);
    }
    let held_speed = state.velocity.x;
    let mut clone = state.clone();
    state.step(&c, &[0.; 5]);
    clone.step(&c, &[0.; 5]);
    assert_eq!(state.velocity, clone.velocity);
    assert!(state.velocity.x > held_speed);
    let release_speed = state.velocity.x;
    state.step(&c, &[0.; 5]);
    assert!((state.velocity.x - release_speed * (1.0 - 6.4 / 30.0)).abs() < 1e-6);
    for _ in 0..40 {
        state.step(&c, &[0.; 5]);
    }
    assert_eq!(state.velocity.x, 0.0);
}

#[test]
fn galaxy_walk_measured_with_mario_leaves_luigi_as_he_was() {
    let run = |character: &str, response: bool| {
        let mut level = fixture();
        level["physics_profile"] = json!("galaxy");
        level["character"] = json!(character);
        if response {
            level["player_physics"]["ground_response"] = json!({
                "start_speed": 0, "drive": 15.6, "drag": 0.28,
                "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8,
                "turn_speed": 6.0,
            });
        }
        let c = compile(level);
        let mut state = State::new(&c, 0);
        for step in 0..40 {
            let stick = if (8..24).contains(&step) { 1.0 } else { 0.0 };
            state.step(&c, &[stick, 0., 0., 0., 0.]);
        }
        (state.position, state.velocity)
    };
    assert_ne!(run("mario", true), run("mario", false));
    assert_eq!(run("luigi", true), run("luigi", false));
}

#[test]
fn stationary_jump_samples_launch_and_release_on_alternating_halves() {
    let mut level = fixture();
    level["physics_profile"] = json!("galaxy");
    level["gravity"]["vector"] = json!([0, -28, 0]);
    level["player_physics"]["stationary_jump_response"] = json!({
        "launch_speed":13.2,"gravity_scale":32.4/28.0,"release_multiplier":2
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    let floor = state.position.y;
    state.step(&c, &[0., 0., 1., 0., 0.]);
    assert!(!state.grounded && (state.position.y - floor - 0.22).abs() < 1e-5);
    assert!((state.velocity.y - 12.66).abs() < 1e-5);
    let mut clone = state.clone();
    state.step(&c, &[0.; 5]);
    clone.step(&c, &[0.; 5]);
    assert!((state.position.y - floor - 0.633).abs() < 1e-5);
    assert!((state.velocity.y - 11.04).abs() < 1e-5);
    assert_eq!(state.position, clone.position);
    assert_eq!(state.velocity, clone.velocity);
    let mut peak = state.position.y;
    for _ in 2..17 {
        state.step(&c, &[0.; 5]);
        peak = peak.max(state.position.y);
    }
    assert!((peak - floor - 1.663).abs() < 1e-5);
    assert!(state.grounded && (state.position.y - floor).abs() < 1e-5);
}

#[test]
fn forward_running_jump_retains_momentum_and_coasts_before_braking() {
    let mut level = fixture();
    level["physics_profile"] = json!("galaxy");
    level["gravity"]["vector"] = json!([0, -28, 0]);
    level["player_physics"]["jump_horizontal_factor"] = json!(1.0);
    level["player_physics"]["running_jump_response"] = json!({
        "vertical":{"launch_speed":13.2,"gravity_scale":32.4/28.0,"release_multiplier":2},
        "drive_acceleration":4.68,"drive_drag":0.2,
        "release_drive_frames":2,"coast_frames":10,"release_speed_multiplier":0.98
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..30 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let floor = state.position.y;
    let speed = state.velocity.x;
    state.step(&c, &[1., 0., 1., 0., 0.]);
    assert!(!state.grounded && (state.position.y - floor - 0.22).abs() < 1e-5);
    assert!((state.velocity.x - speed).abs() < 1e-5);
    let mut turn = state.clone();
    turn.step(&c, &[0., 1., 0., 0., 0.]);
    assert!(turn.velocity.z > 0.0 && (turn.position.y - floor - 0.633).abs() < 1e-5);
    state.step(&c, &[0.; 5]);
    let coasting = state.velocity.x;
    assert!((coasting - speed - 0.15574).abs() < 1e-5);
    let mut restored = state.clone();
    for _ in 0..5 {
        state.step(&c, &[0.; 5]);
        assert!((state.velocity.x - coasting).abs() < 1e-5);
        restored.step(&c, &[0.; 5]);
    }
    state.step(&c, &[0.; 5]);
    restored.step(&c, &[0.; 5]);
    assert!((state.velocity.x - coasting * 0.98 * 0.98).abs() < 1e-5);
    assert_eq!(state.position, restored.position);
    assert_eq!(state.velocity, restored.velocity);
}

/// What `tools/ds_responses.py` gives an imported Super Mario 64 DS course, in metres.
fn measured_ds(mut level: Value) -> Value {
    let unit = 0.3;
    level["player_physics"]["ground_response"] = json!({
        "top_speed": 36.0 * unit, "start_speed": 0.0, "drive": 9.0, "drag": 0.0, "coast_deceleration": 9.0,
        "brake_deceleration": 6.3, "brake_threshold": 13.4 * unit, "release_cap": 13.4 * unit,
        "reverse_deceleration": 25.2, "start_delay_controls": 1, "release_delay_controls": 3,
        "landing": {"hold_controls": 2, "speed_limit": 28.8 * unit, "deceleration": 36.0},
        "crouch_keeps_speed": true, "turn_speed": 6.0,
    });
    level["player_physics"]["discrete_gravity"] =
        json!({"held_rising": 0.8125, "released_rising": 2.0});
    level["player_physics"]["air_jump_response"] = json!({
        "drive": 11.7, "coast_deceleration": 4.5, "limit_deceleration": 0.0,
        "forward_threshold": 1000.0, "reverse_threshold": 1000.0, "lateral_speed": 3.0,
        "forward_limit": 29.7 * unit,
    });
    level
}

fn planar_speed(state: &State) -> f32 {
    Vec3::new(state.velocity.x, 0.0, state.velocity.z).length()
}

#[test]
fn ds_run_starts_a_control_late_gains_a_unit_each_and_lets_go_three_controls_late() {
    let c = compile(measured_ds(fixture()));
    let mut state = State::new(&c, 0);
    // Settle on the floor first: a landing slows the control after it.
    for _ in 0..10 {
        state.step(&c, &[0.; 5]);
    }
    let mut speeds = vec![];
    for control in 0..70 {
        let stick = if control < 42 { 1.0 } else { 0.0 };
        state.step(&c, &[stick, 0., 0., 0., 0.]);
        speeds.push(planar_speed(&state) / 0.3);
    }
    assert!(speeds[0] < 1e-3, "{speeds:?}");
    for control in 1..=36 {
        assert!(
            (speeds[control] - control as f32).abs() < 1e-3,
            "{control} {speeds:?}"
        );
    }
    // The pad is let go at control 42, and the speed keeps through control 44.
    assert!((speeds[44] - 36.0).abs() < 1e-3);
    assert!((speeds[45] - 13.4).abs() < 1e-3 && (speeds[46] - 12.7).abs() < 1e-3);
    assert!(speeds[69] < 1e-3);
}

#[test]
fn ds_standing_jump_rises_by_the_recorded_rule_and_a_tap_cuts_it_short() {
    let c = compile(measured_ds(fixture()));
    let apex = |held: usize| {
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        let floor = state.position.y;
        let mut apex = floor;
        for control in 0..60 {
            let jump = if control < held { 1.0 } else { 0.0 };
            state.step(&c, &[0., 0., jump, 0., 0.]);
            apex = apex.max(state.position.y);
        }
        assert!(state.grounded);
        (apex - floor) / 0.01
    };
    // 110 and 241.5 game units were recorded in the game, by the rule within 0.034.
    assert!((apex(1) - 110.0).abs() < 0.1, "{}", apex(1));
    assert!((apex(40) - 241.5).abs() < 0.1, "{}", apex(40));
}

#[test]
fn ds_running_jump_keeps_four_fifths_of_the_speed_and_gains_to_the_limit() {
    let c = compile(measured_ds(fixture()));
    let mut state = State::new(&c, 0);
    for _ in 0..40 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    state.step(&c, &[1., 0., 1., 0., 0.]);
    assert!(
        (planar_speed(&state) / 0.3 - 28.8).abs() < 0.01,
        "{}",
        planar_speed(&state)
    );
    state.step(&c, &[1., 0., 1., 0., 0.]);
    assert!(
        (planar_speed(&state) / 0.3 - 29.6).abs() < 0.01,
        "{}",
        planar_speed(&state)
    );
    state.step(&c, &[1., 0., 1., 0., 0.]);
    assert!((planar_speed(&state) / 0.3 - 29.7).abs() < 0.01);
    state.step(&c, &[0.; 5]);
    assert!((planar_speed(&state) / 0.3 - 29.2).abs() < 0.01);
}

#[test]
fn ds_responses_need_the_ds_profile_and_keep_to_mario() {
    let mut other = measured_ds(fixture());
    other["physics_profile"] = json!("mario64");
    assert!(CompiledLevel::new(serde_json::from_value::<Level>(other).unwrap(), "").is_err());
    let run = |character: &str, responses: bool| {
        let mut level = fixture();
        level["character"] = json!(character);
        if responses {
            level = measured_ds(level);
        }
        let c = compile(level);
        let mut state = State::new(&c, 0);
        for control in 0..60 {
            let (stick, jump) = if control < 30 {
                (1.0, 0.0)
            } else {
                (0.5, (control % 7 < 3) as u8 as f32)
            };
            state.step(&c, &[stick, 0., jump, 0., 0.]);
        }
        (state.position, state.velocity)
    };
    assert_ne!(run("mario", true), run("mario", false));
    // Luigi keeps his own walk, jump and gravity.
    assert_eq!(run("luigi", true), run("luigi", false));
}

/// `apply_slope_decel` takes 2.0, 0.7 or 0.2 times its coefficient by floor class, and
/// `set_mario_action_moving` gives a walk on a very slippery floor no start speed.
#[test]
fn slippery_floors_brake_slowly_and_ice_gives_a_walk_no_start_speed() {
    let run = |surface: &str| {
        let mut level = fixture();
        level["physics_profile"] = json!("mario64");
        level["platforms"] = json!([]);
        let (low, high) = (-110.0, 110.0);
        level["meshes"] = json!([{
            "id": "pad",
            "vertices": [[low, 0, low], [low, 0, high], [high, 0, high], [high, 0, low]],
            "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": [surface, surface]
        }]);
        level["player_physics"]["jump_response"] = json!({
            "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
            "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
        });
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        });
        level["player_physics"]["n64_turnaround_motion"] = json!(true);
        level["player_physics"]["n64_landing_recovery"] = json!(true);
        level["player_physics"]["n64_walking"] = json!(true);
        let c = compile(level);
        let mut state = State::new(&c, 0);
        for _ in 0..30 {
            state.step(&c, &[0.; 5]);
        }
        state.step(&c, &[1., 0., 0., 0., 0.]);
        let first = state.velocity.x;
        for _ in 0..60 {
            state.step(&c, &[1., 0., 0., 0., 0.]);
        }
        let mut speeds = vec![];
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
            speeds.push(state.velocity.x);
        }
        (first, speeds)
    };
    let (first, plain) = run("SURFACE_DEFAULT");
    let (slippery_first, slippery) = run("SURFACE_SLIPPERY");
    let (ice_first, ice) = run("SURFACE_ICE");
    assert!((first - (2.4 + 0.33 - 2.4 / 43.0)).abs() < 1e-3, "{first}");
    assert!((slippery_first - first).abs() < 1e-4);
    assert!((ice_first - 0.33).abs() < 1e-3, "{ice_first}");
    // The release control brakes by the floor's own step: 1.2, 0.42 and 0.12 m/s.
    for (speeds, step) in [(&plain, 1.2), (&slippery, 0.42), (&ice, 0.12)] {
        for pair in speeds.windows(2).take(3) {
            assert!((pair[0] - pair[1] - step).abs() < 1e-3, "{step} {speeds:?}");
        }
    }
}

/// `mario_update_windy_ground`: a standing Mario is pushed along the wind by 3.2 plus the
/// frame counter mod 4 units/frame, a walking one by half its speed times the cosine to
/// the wind, and none of it is speed he keeps.
#[test]
fn ground_wind_pushes_a_standing_mario_and_a_walker_across_it_not() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["platforms"] = json!([]);
    level["meshes"] = json!([{
        "id": "pad",
        "vertices": [[-110, 0, -110], [-110, 0, 110], [110, 0, 110], [110, 0, -110]],
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "surfaces": ["SURFACE_HORIZONTAL_WIND@64", "SURFACE_HORIZONTAL_WIND@64"]
    }]);
    level["player_physics"]["jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 9.6, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7, "coast_deceleration": 9.0,
        "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
    });
    level["player_physics"]["n64_turnaround_motion"] = json!(true);
    level["player_physics"]["n64_landing_recovery"] = json!(true);
    level["player_physics"]["n64_walking"] = json!(true);
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..4 {
        state.step(&c, &[0.; 5]);
    }
    // Standing, the wind (towards +x, 90 degrees) moves him 0.96 to 1.86 m/s, and he keeps none.
    let before = state.position.x;
    state.step(&c, &[0.; 5]);
    let moved = (state.position.x - before) * 30.0;
    assert!((0.96 - 1e-3..=1.86 + 1e-3).contains(&moved), "{moved}");
    assert!(state.velocity.x.abs() < 1e-4, "{}", state.velocity.x);
    // Walking forward, along +z, across the wind: no push.
    let across = state.position.x;
    for _ in 0..20 {
        state.step(&c, &[0., 1., 0., 0., 0.]);
    }
    // The first controls of the walk still stand (the push ends as the walk begins).
    assert!(
        state.position.x - across < 0.2,
        "{}",
        state.position.x - across
    );
    let steady = state.position.x;
    for _ in 0..20 {
        state.step(&c, &[0., 1., 0., 0., 0.]);
    }
    assert!((state.position.x - steady).abs() < 1e-3);
    // Jumping over horizontal wind applies `check_horizontal_wind`: +0.36 m/s per control along +X,
    // retaining pre-jump Z speed instead of scaling by 0.8 and capping speed projection on landing.
    let pre_z = state.velocity.z;
    let pre_x = state.position.x;
    for i in 0..26 {
        state.step(&c, &[0., 1., if i < 8 { 1. } else { 0. }, 0., 0.]);
        if i == 0 {
            assert!(!state.grounded);
            assert!(
                (state.velocity.x - 0.36).abs() < 1e-3,
                "{}",
                state.velocity.x
            );
            assert!(
                (state.velocity.z - pre_z).abs() < 0.05,
                "{} vs {pre_z}",
                state.velocity.z
            );
        }
    }
    assert!(
        state.position.x - pre_x > 3.5,
        "airborne wind drift too small: {}",
        state.position.x - pre_x
    );
}

fn galaxy_fixture(extra: Value) -> CompiledLevel {
    let mut level = fixture();
    level["physics_profile"] = json!("galaxy");
    level["gravity"]["vector"] = json!([0, -28, 0]);
    level["player_physics"] = json!({
        "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2},
        "run_speed": 10.0, "combo_seconds": 0.14, "combo_from_landing": true, "combo_min_speed": 0,
    });
    for (key, value) in extra.as_object().unwrap() {
        level["player_physics"][key] = value.clone();
    }
    compile(level)
}

const AIR_SPIN: fn() -> Value = || {
    json!({"air_spin_response": {"lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
        "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.62}})
};

#[test]
fn the_first_air_spin_lifts_by_the_measured_table_and_a_second_does_nothing() {
    let c = galaxy_fixture(AIR_SPIN());
    let flight = |presses: &[usize]| {
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        let floor = state.position.y;
        state.step(&c, &[0., 0., 1., 0., 0.]);
        let mut heights = vec![];
        for control in 0..40 {
            let spin = if presses.contains(&control) { 1.0 } else { 0.0 };
            state.step(&c, &[0., 0., 0., 0., spin]);
            heights.push(state.position.y - floor);
        }
        heights
    };
    let plain = flight(&[]);
    let spun = flight(&[4]);
    // The control of the press falls as usual and the next rises by 23.5 cm.
    assert!((spun[4] - plain[4]).abs() < 1e-5);
    assert!(
        (spun[5] - spun[4] - 0.235).abs() < 2e-3,
        "{:?}",
        &spun[3..8]
    );
    assert!((spun[6] - spun[5] - 0.225).abs() < 2e-3);
    assert!(
        spun.iter().cloned().fold(0.0, f32::max) > plain.iter().cloned().fold(0.0, f32::max) + 1.5
    );
    // A second press in the same flight changes nothing.
    assert_eq!(flight(&[4, 20]), spun);
    // A new flight can spin again.
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    for round in 0..2 {
        let floor = state.position.y;
        state.step(&c, &[0., 0., 1., 0., 0.]);
        let mut peak = 0.0f32;
        for control in 0..60 {
            state.step(&c, &[0., 0., 0., 0., if control == 4 { 1. } else { 0. }]);
            peak = peak.max(state.position.y - floor);
            if state.grounded {
                break;
            }
        }
        assert!(peak > 3.5, "round {round}: {peak}");
        state.step(&c, &[0.; 5]);
        state.step(&c, &[0.; 5]);
    }
}

#[test]
fn the_air_spin_response_needs_the_galaxy_profile_and_mario() {
    let mut level = fixture();
    level["player_physics"]["air_spin_response"] = AIR_SPIN()["air_spin_response"].clone();
    assert!(CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").is_err());
    let lift = |character: &str| {
        let mut level = fixture();
        level["physics_profile"] = json!("galaxy");
        level["character"] = json!(character);
        level["player_physics"]["air_spin_response"] = AIR_SPIN()["air_spin_response"].clone();
        let c = compile(level);
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        state.step(&c, &[0., 0., 1., 0., 0.]);
        for _ in 0..3 {
            state.step(&c, &[0.; 5]);
        }
        state.step(&c, &[0., 0., 0., 0., 1.]);
        state.step(&c, &[0.; 5]);
        state.velocity.y
    };
    // Mario's tape holds the speed; Luigi keeps the generic boost.
    assert!(lift("mario") > 6.5, "{}", lift("mario"));
    assert!(lift("luigi") < 6.5);
}

#[test]
fn a_spin_on_the_ground_holds_a_standing_mario_and_slows_a_running_one() {
    let ground = json!({"ground_response": {"start_speed": 0, "drive": 22.0, "drag": 2.6, "top_speed": 7.8,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        "spin": {"controls": 18, "speed": 3.93, "relax": 0.86}}});
    let c = galaxy_fixture(ground);
    let mut standing = State::new(&c, 0);
    for _ in 0..3 {
        standing.step(&c, &[0.; 5]);
    }
    standing.step(&c, &[0., 0., 0., 0., 1.]);
    let start = standing.position;
    for _ in 0..16 {
        standing.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!((standing.position - start).length() < 1e-4);
    for _ in 0..12 {
        standing.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!((standing.position - start).length() > 0.1);
    let mut running = State::new(&c, 0);
    for _ in 0..40 {
        running.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let before = running.velocity.length();
    running.step(&c, &[1., 0., 0., 0., 1.]);
    let mut last = running.velocity.length();
    assert!(before > 7.0 && last > 7.0);
    for _ in 0..12 {
        running.step(&c, &[1., 0., 0., 0., 0.]);
        assert!(running.velocity.length() <= last + 1e-5);
        last = running.velocity.length();
    }
    assert!((3.9..4.7).contains(&last), "{last}");
}

#[test]
fn a_press_right_after_a_landing_is_a_higher_double_jump_and_the_next_is_ordinary() {
    let c = galaxy_fixture(json!({
        "double_jump_response": {"launch_speed": 15.6, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2},
    }));
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    let mut peaks = vec![];
    for wait in [1usize, 1, 8] {
        let floor = state.position.y;
        let mut peak = 0.0f32;
        state.step(&c, &[0., 0., 1., 0., 0.]);
        for _ in 0..80 {
            peak = peak.max(state.position.y - floor);
            if state.grounded {
                break;
            }
            state.step(&c, &[0.; 5]);
        }
        peaks.push(peak);
        for _ in 0..wait.saturating_sub(1) + 1 {
            state.step(&c, &[0.; 5]);
        }
        if wait == 8 {
            break;
        }
    }
    assert!(peaks[1] > peaks[0] + 0.5, "{peaks:?}");
    assert!((peaks[2] - peaks[0]).abs() < 0.05, "{peaks:?}");
}

#[test]
fn a_landing_turns_the_speed_by_the_measured_map_and_holds_it_one_control() {
    let ground = json!({
        "ground_response": {"start_speed": 0, "drive": 22.0, "drag": 2.6, "top_speed": 7.8,
            "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
            "landing_map": [1.24, -2.16]},
        "running_jump_response": {"vertical": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0, "release_multiplier": 2},
            "drive_acceleration": 3.87, "drive_drag": 0.0, "release_drive_frames": 2, "coast_frames": 10,
            "release_speed_multiplier": 0.98},
    });
    let c = galaxy_fixture(ground);
    let mut state = State::new(&c, 0);
    for _ in 0..14 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    state.step(&c, &[1., 0., 1., 0., 0.]);
    let mut air_speed = 0.0;
    for _ in 0..80 {
        if state.grounded {
            break;
        }
        air_speed = state.velocity.length();
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(state.grounded);
    state.step(&c, &[1., 0., 0., 0., 0.]);
    let held = state.velocity.length();
    state.step(&c, &[1., 0., 0., 0., 0.]);
    let next = state.velocity.length();
    assert!(held < air_speed - 0.5, "{air_speed} {held}");
    assert!(next > held, "{held} {next}");
}

#[test]
fn ds_ground_pound_hops_for_twelve_controls_stands_one_and_falls_faster_each_control() {
    let mut level = measured_ds(fixture());
    level["player_physics"]["ground_pound_response"] =
        json!({"hop_controls": 12, "rise_speed": 6.0 * 0.3, "fall_speed": 50.0 * 0.3});
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..10 {
        state.step(&c, &[0.; 5]);
    }
    state.step(&c, &[0., 0., 1., 0., 0.]);
    for _ in 0..4 {
        state.step(&c, &[0.; 5]);
    }
    assert!(!state.grounded);
    let mut steps = vec![];
    let mut before = state.position.y;
    state.step(&c, &[0., 0., 0., 1., 0.]);
    for control in 0..20 {
        steps.push((state.position.y - before) / 0.01);
        before = state.position.y;
        state.step(&c, &[0., 0., 0., if control < 2 { 1. } else { 0. }, 0.]);
        if state.grounded {
            break;
        }
    }
    // Units per control: gravity on a standstill, twelve rising by 6, gravity on a standstill, then 54, 58, 62...
    assert!((steps[0] + 4.0).abs() < 0.05, "{steps:?}");
    for rise in &steps[1..13] {
        assert!((rise - 6.0).abs() < 0.05, "{steps:?}");
    }
    assert!((steps[13] + 4.0).abs() < 0.05, "{steps:?}");
    assert!((steps[14] + 54.0).abs() < 0.05, "{steps:?}");
    assert!((steps[15] + 58.0).abs() < 0.05, "{steps:?}");
}

fn galaxy_moves() -> Value {
    json!({"backflip_delay": 1, "backflip_hold": 8, "backflip_decay": 0.961, "long_jump_lag": 0.195,
        "long_jump_lag_forward": 0.082, "long_jump_rise_gain": 0.126, "long_jump_fall_loss": 0.108,
        "pound_press_speed": 5.52, "pound_hang_controls": 7,
        "pound_fall": [3.6, 17.79, 30.27, 40.83, 49.806, 57.4356, 63.9208, 69.4331, 74.1187, 78.1014,
            81.4867, 84.3642]})
}

#[test]
fn the_galaxy_backflip_leaves_a_control_late_keeps_its_speed_and_then_loses_a_share_each_control() {
    let c = galaxy_fixture(
        json!({"galaxy_moves": galaxy_moves(), "backflip_speed": 19.47,
        "backflip_horizontal": 3.0, "air_gravity_scale": 32.4 / 28.0}),
    );
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    let floor = state.position.y;
    state.step(&c, &[0., 0., 1., 1., 0.]);
    assert!(state.grounded && (state.position.y - floor).abs() < 1e-4);
    state.step(&c, &[0., 0., 0., 0., 0.]);
    assert!(
        !state.grounded && state.position.y - floor > 0.5,
        "{}",
        state.position.y - floor
    );
    let mut speeds = vec![];
    for _ in 0..18 {
        let flat = state.velocity - Vec3::Y * state.velocity.y;
        speeds.push(flat.length());
        state.step(&c, &[0.; 5]);
    }
    for speed in &speeds[..8] {
        assert!((speed - 3.0).abs() < 1e-3, "{speeds:?}");
    }
    assert!((speeds[9] / speeds[8] - 0.961).abs() < 2e-3, "{speeds:?}");
    assert!((speeds[14] / speeds[13] - 0.961).abs() < 2e-3, "{speeds:?}");
}

#[test]
fn the_galaxy_pound_falls_a_little_hangs_and_then_falls_faster_each_control() {
    let c =
        galaxy_fixture(json!({"galaxy_moves": galaxy_moves(), "air_gravity_scale": 32.4 / 28.0}));
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    state.step(&c, &[0., 0., 1., 0., 0.]);
    for _ in 0..4 {
        state.step(&c, &[0.; 5]);
    }
    assert!(!state.grounded);
    let mut drops = vec![];
    let mut before = state.position.y;
    state.step(&c, &[0., 0., 0., 1., 0.]);
    for control in 0..14 {
        drops.push(before - state.position.y);
        before = state.position.y;
        state.step(&c, &[0., 0., 0., if control < 2 { 1. } else { 0. }, 0.]);
        if state.grounded {
            break;
        }
    }
    // Centimetres a control: the press falls 18.4, seven controls hang, then 12, 59.3, 100.9, 136.1.
    assert!((drops[0] - 0.184).abs() < 2e-3, "{drops:?}");
    for hang in &drops[1..8] {
        assert!(hang.abs() < 1e-4, "{drops:?}");
    }
    for (index, expected) in [0.12f32, 0.593].iter().enumerate() {
        assert!((drops[8 + index] - expected).abs() < 2e-3, "{drops:?}");
    }
}

fn galaxy_turning_ground() -> Value {
    json!({"ground_response": {"start_speed": 0.0, "drive": 22.0, "drag": 2.6, "top_speed": 7.8,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
        "turn": {"min_speed": 3.0, "steps": [0.1047, 0.1745, 0.1745, 0.192, 0.2094, 0.2443, 0.2618,
            0.2793, 0.2967, 0.2967, 0.3142, 0.3142]}}})
}

#[test]
fn a_galaxy_run_swings_to_a_turned_stick_in_measured_steps_and_keeps_its_speed() {
    let c = galaxy_fixture(galaxy_turning_ground());
    let mut state = State::new(&c, 0);
    for _ in 0..8 {
        state.step(&c, &[0.; 5]);
    }
    for _ in 0..24 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let start = state.velocity.length();
    assert!(start > 6.0, "{start}");
    let mut angles = vec![];
    for _ in 0..12 {
        state.step(&c, &[0., 1., 0., 0., 0.]);
        angles.push(state.velocity.z.atan2(state.velocity.x).to_degrees());
        assert!(
            state.velocity.length() >= start - 0.02,
            "{}",
            state.velocity.length()
        );
    }
    // 6, 16, 26, 37 degrees... the heading swings round, and 90 degrees takes nine controls or fewer.
    assert!((angles[2] - 26.0).abs() < 1.5, "{angles:?}");
    assert!((angles[8] - 90.0).abs() < 0.5, "{angles:?}");
}

#[test]
fn the_galaxy_long_jump_launches_part_way_into_its_control() {
    let run = |lag: f32, forward: f32| {
        let mut moves = galaxy_moves();
        moves["long_jump_lag"] = json!(lag);
        moves["long_jump_lag_forward"] = json!(forward);
        let mut level = json!({"galaxy_moves": moves, "long_jump_speed": 9.5, "long_jump_forward": 10.0,
            "long_jump_gravity_scale": 17.1 / 28.0, "air_gravity_scale": 32.4 / 28.0});
        for (key, value) in galaxy_turning_ground().as_object().unwrap() {
            level[key] = value.clone();
        }
        let c = galaxy_fixture(level);
        let mut state = State::new(&c, 0);
        for _ in 0..8 {
            state.step(&c, &[0.; 5]);
        }
        for _ in 0..20 {
            state.step(&c, &[1., 0., 0., 0., 0.]);
        }
        state.step(&c, &[1., 0., 0., 1., 0.]);
        state.step(&c, &[1., 0., 1., 1., 0.]);
        assert!(!state.grounded);
        state.position
    };
    let whole = run(0.0, 0.0);
    let lagging = run(0.195, 0.082);
    assert!(
        (whole.y - lagging.y - 0.195).abs() < 1e-3,
        "{whole} {lagging}"
    );
    assert!(
        (whole.x - lagging.x - 0.082).abs() < 2e-3,
        "{whole} {lagging}"
    );
}

#[test]
fn galaxy_moves_need_the_galaxy_profile() {
    let mut level = fixture();
    level["player_physics"]["galaxy_moves"] = galaxy_moves();
    assert!(CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").is_err());
}
