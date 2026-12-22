//! The optional jump sequence of the decompilation (`player_physics.galaxy_jump`): three heights,
//! and the button pressed just before a landing.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

fn arena(rule: bool) -> CompiledLevel {
    let mut value = json!({
        "schema_version": 1, "id": "jump", "name": "Jump",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.55, -140.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 300.0]}],
        "player_physics": {
            "galaxy_air": {"frame_law": {}}, "air_gravity_scale": 32.4 / 28.0,
            "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                                         "release_multiplier": 2.0},
            "double_jump_response": {"launch_speed": 15.6, "gravity_scale": 32.4 / 28.0,
                                     "release_multiplier": 2.0},
            "combo_seconds": 0.14, "combo_from_landing": true, "combo_min_speed": 0.0,
            "ground_response": {
                "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
                "top_speed": 7.8, "crouch_keeps_run_above": 4.0, "undriven_drag": 2.92
            }
        }
    });
    if rule {
        value["player_physics"]["galaxy_jump"] = json!({});
    }
    let level: Level = serde_json::from_value(value).unwrap();
    CompiledLevel::new(level, "").unwrap()
}

/// Launch speeds of three jumps in a row, each pressed on the first control on the floor.
fn sequence(c: &CompiledLevel, stick: f32) -> Vec<f32> {
    let mut s = State::new(c, 0);
    for _ in 0..60 {
        s.step(c, &[0., stick, 0., 0., 0.]);
    }
    let mut speeds = Vec::new();
    for _ in 0..200 {
        let jump = f32::from(s.grounded);
        let grounded = s.grounded;
        s.step(c, &[0., stick, jump, 0., 0.]);
        if grounded && !s.grounded {
            speeds.push(s.velocity.y);
        }
        if speeds.len() == 3 {
            break;
        }
    }
    speeds
}

fn near(speeds: &[f32], expected: [f32; 3]) {
    // One frame of gravity passes before the control ends.
    assert!(
        speeds
            .iter()
            .zip(expected)
            .all(|(speed, expected)| (0.0..1.2).contains(&(expected - speed))),
        "{speeds:?} {expected:?}"
    );
}

#[test]
fn a_run_makes_three_heights_and_a_standing_one_only_two() {
    near(&sequence(&arena(true), 1.0), [13.2, 15.6, 21.6]);
    near(&sequence(&arena(true), 0.0), [13.2, 15.6, 13.2]);
}

#[test]
fn a_half_pushed_stick_jumps_as_high() {
    near(&sequence(&arena(true), 0.5), [13.2, 15.6, 13.2]);
}

/// The control of the second takeoff after a press `before` controls ahead of the landing.
fn takeoff(c: &CompiledLevel, before: usize) -> Option<usize> {
    let landing = |press: Option<usize>| {
        let mut s = State::new(c, 0);
        for _ in 0..20 {
            s.step(c, &[0.; 5]);
        }
        let mut landed = None;
        let mut fall = 0.0f32;
        for i in 0..60 {
            let jump = i == 0 || press == Some(i);
            s.step(c, &[0., 0., f32::from(jump), 0., 0.]);
            if i > 3 && s.grounded && landed.is_none() {
                landed = Some(i);
            }
            // He can land and take off within one control.
            if i > 3 && s.velocity.y > 5.0 && fall <= 0.0 {
                return (landed, Some(i));
            }
            fall = s.velocity.y;
        }
        (landed, None)
    };
    let landed = landing(None).0.unwrap();
    landing(Some(landed - before)).1.map(|i| i - landed)
}

#[test]
fn a_press_just_before_landing_jumps_and_an_early_one_is_lost() {
    let (with, without) = (arena(true), arena(false));
    assert!(takeoff(&with, 1).is_some_and(|controls| controls <= 1));
    assert_eq!(takeoff(&with, 5), None);
    assert_eq!(takeoff(&without, 1), None);
}

#[test]
fn the_speed_after_a_control_is_the_one_of_its_last_frame() {
    // 22 units on the frame that takes off, then 0.9 less on each of two frames per control.
    let c = arena(true);
    let mut s = State::new(&c, 0);
    for _ in 0..20 {
        s.step(&c, &[0.; 5]);
    }
    for control in 0..10 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
        let expected = 13.2 - 1.08 * control as f32;
        assert!(
            (s.velocity.y - expected).abs() < 0.01,
            "{control} {}",
            s.velocity.y
        );
    }
}

/// Height of a standing jump with the button held for `held` controls.
fn apex(c: &CompiledLevel, held: usize) -> f32 {
    let mut s = State::new(c, 0);
    for _ in 0..20 {
        s.step(c, &[0.; 5]);
    }
    let (floor, mut top) = (s.position.y, 0.0f32);
    for i in 0..40 {
        s.step(c, &[0., 0., f32::from(i < held), 0., 0.]);
        top = top.max(s.position.y - floor);
    }
    top
}

#[test]
fn a_held_jump_rises_as_high_as_in_the_game() {
    // 22 units on the first frame, then 0.9 less on every one: 280 units.
    let height = apex(&arena(true), 40);
    assert!((height - 2.80).abs() < 0.02, "{height}");
    assert!((apex(&arena(false), 40) - height).abs() < 0.02);
    // Let go at once, 166.3 units.
    let tap = apex(&arena(true), 1);
    assert!((tap - 1.663).abs() < 0.01, "{tap}");
}

#[test]
fn a_backflip_faces_ahead_and_the_stick_steers_it_that_way() {
    let c = arena(true);
    let level = |stick: f32| {
        let mut s = State::new(&c, 0);
        for _ in 0..20 {
            s.step(&c, &[0.; 5]);
        }
        for _ in 0..4 {
            s.step(&c, &[0., 0., 0., 1., 0.]);
        }
        for _ in 0..4 {
            s.step(&c, &[0., 0., 1., 1., 0.]);
        }
        assert!(!s.grounded);
        let ahead = s.facing;
        let first = s.velocity.dot(ahead);
        for _ in 0..10 {
            s.step(&c, &[0., stick, 0., 0., 0.]);
        }
        assert!(s.facing.dot(ahead) > 0.999, "{}", s.facing);
        (first, s.velocity.dot(ahead))
    };
    // Dolphin, both games: he flies backwards and faces ahead, so the stick held ahead slows him
    // and never turns him round.
    let (first, held) = level(1.0);
    let (_, free) = level(0.0);
    assert!((first + 3.5).abs() < 0.01, "{first}");
    assert!(free < 0.75 * first, "{free}");
    assert!(held > free + 0.5, "{free} {held}");
}

/// The highest point of a standing jump with these controls of the button, held from then on.
fn height(c: &CompiledLevel, button: &[f32]) -> f32 {
    let mut s = State::new(c, 0);
    for _ in 0..20 {
        s.step(c, &[0.; 5]);
    }
    let floor = s.position.y;
    (0..40)
        .map(|control| {
            let held = button.get(control).copied().unwrap_or(1.0);
            s.step(c, &[0., 0., held, 0., 0.]);
            s.position.y - floor
        })
        .take_while(|height| *height > 0.0)
        .fold(0.0, f32::max)
}

#[test]
fn a_button_let_go_counts_for_the_whole_rise() {
    let c = arena(true);
    let full = height(&c, &[1.]);
    let mut never = vec![0.0; 40];
    never[0] = 1.0;
    let (low, again) = (height(&c, &never), height(&c, &[1., 0.]));
    assert!((again - low).abs() < 1e-3, "{again} {low}");
    assert!(full > low + 0.5, "{full} {low}");
    // Without the rule a second press gives him the height back, as before.
    let c = arena(false);
    assert!(height(&c, &[1., 0.]) > height(&c, &never) + 0.5);
}
