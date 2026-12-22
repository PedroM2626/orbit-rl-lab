//! Luigi in Super Mario Galaxy (`player_physics.galaxy_luigi`): Mario's laws with the constants
//! of his own table. Expected values are worked out from the table, in units per 60 Hz frame.
#![recursion_limit = "256"]
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const UNIT: f32 = 0.6;

fn arena(character: &str, rule: bool) -> CompiledLevel {
    let mut value = json!({
        "schema_version": 1, "id": "luigi", "name": "Luigi", "character": character,
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.55, -140.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 300.0]}],
        "player_physics": {
            "galaxy_air": {"frame_law": {}}, "galaxy_jump": {}, "galaxy_shake": true,
            "galaxy_wall": {}, "terminal_speed": 21.0,
            "air_gravity_scale": 32.4 / 28.0,
            "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                                         "release_multiplier": 2.0},
            "running_jump_response": {
                "vertical": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                             "release_multiplier": 2.0},
                "drive_acceleration": 3.87, "drive_drag": 0.0, "release_drive_frames": 2,
                "coast_frames": 10, "release_speed_multiplier": 0.98, "apex_boost": 1.09,
                "descent_rate": 0.04, "descent_target": 3.93, "release_deceleration": 0.153},
            "air_spin_response": {"lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
                "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.62},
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
                    "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98], "stick_delay_frames": 3}
            }
        }
    });
    if rule {
        value["player_physics"]["galaxy_luigi"] = json!({});
    }
    let level: Level = serde_json::from_value(value).unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn run(c: &CompiledLevel, s: &mut State, controls: usize, stick: f32) -> f32 {
    for _ in 0..controls {
        s.step(c, &[0., stick, 0., 0., 0.]);
    }
    s.velocity.length()
}

/// Height of a standing jump with the button held.
fn height(c: &CompiledLevel) -> f32 {
    let mut s = State::new(c, 0);
    run(c, &mut s, 20, 0.0);
    let floor = s.position.y;
    let mut top = floor;
    for _ in 0..60 {
        s.step(c, &[0., 0., 1., 0., 0.]);
        top = top.max(s.position.y);
    }
    top - floor
}

#[test]
fn he_runs_faster_and_takes_longer_to_get_there() {
    let (mario, luigi) = (arena("mario", true), arena("luigi", true));
    let (mut m, mut l) = (State::new(&mario, 0), State::new(&luigi, 0));
    let early = (run(&mario, &mut m, 12, 1.0), run(&luigi, &mut l, 12, 1.0));
    assert!(early.1 < early.0, "{early:?}");
    let full = (run(&mario, &mut m, 120, 1.0), run(&luigi, &mut l, 120, 1.0));
    assert!((full.0 - 13.0 * UNIT).abs() < 0.03, "{full:?}");
    assert!((full.1 - 15.0 * UNIT).abs() < 0.03, "{full:?}");
}

#[test]
fn he_slides_where_mario_stops() {
    let slide = |character| {
        let c = arena(character, true);
        let mut s = State::new(&c, 0);
        run(&c, &mut s, 120, 1.0);
        let from = s.position;
        run(&c, &mut s, 60, 0.0);
        assert!(s.velocity.length() < 0.01, "{}", s.velocity);
        s.position.distance(from)
    };
    // The run left after n frames is 0.85^n and 0.95^n of 0.13 and of 0.15 m per frame.
    let (mario, luigi) = (slide("mario"), slide("luigi"));
    assert!((0.7..1.3).contains(&mario), "{mario}");
    assert!((2.7..3.5).contains(&luigi), "{luigi}");
}

#[test]
fn his_jump_rises_higher_by_the_ratio_of_the_gravities() {
    let (mario, luigi) = (height(&arena("mario", true)), height(&arena("luigi", true)));
    let ratio = luigi / mario;
    assert!((ratio - 1.8 / 1.6).abs() < 0.01, "{luigi} over {mario}");
}

#[test]
fn his_spin_starts_faster_and_dies_sooner() {
    let lift = |character| {
        let c = arena(character, true);
        let mut s = State::new(&c, 0);
        run(&c, &mut s, 20, 0.0);
        s.position.y += 20.0;
        s.grounded = false;
        run(&c, &mut s, 2, 0.0);
        let speeds: Vec<f32> = (0..16)
            .map(|k| {
                s.step(&c, &[0., 0., 0., 0., f32::from(k < 2)]);
                s.velocity.y
            })
            .collect();
        let first = speeds.iter().position(|&v| v > 5.0).unwrap();
        (speeds[first], speeds[first + 10])
    };
    let (mario, luigi) = (lift("mario"), lift("luigi"));
    assert!((mario.0 - 7.05).abs() < 0.02 && (mario.1 - 4.05).abs() < 0.02);
    assert!((luigi.0 - 11.9 * UNIT).abs() < 0.02, "{luigi:?}");
    assert!((luigi.1 - 2.9 * UNIT).abs() < 0.02, "{luigi:?}");
}

#[test]
fn a_run_let_go_after_a_landing_stops_as_fast_for_both() {
    // Dolphin, both games: for 30 frames after a landing the run keeps 0.8 of itself a frame,
    // whoever runs. Luigi keeps 0.95 of any other run, so he tells the two apart.
    let kept = |jumps: bool| {
        let c = arena("luigi", true);
        let mut s = State::new(&c, 0);
        run(&c, &mut s, 100, 1.0);
        if jumps {
            s.step(&c, &[0., 1., 1., 0., 0.]);
            while !s.grounded {
                s.step(&c, &[0., 1., 0., 0., 0.]);
            }
            run(&c, &mut s, 2, 1.0);
        }
        run(&c, &mut s, 3, 0.0);
        let before = s.velocity.length();
        run(&c, &mut s, 1, 0.0) / before
    };
    let (after_jump, run) = (kept(true), kept(false));
    assert!((after_jump - 0.8 * 0.8).abs() < 0.01, "{after_jump}");
    assert!((run - 0.95 * 0.95).abs() < 0.01, "{run}");
}

#[test]
fn mario_and_a_luigi_without_the_rule_stay_as_they_were() {
    let tape = |character, rule| {
        let c = arena(character, rule);
        let mut s = State::new(&c, 0);
        for k in 0..200 {
            s.step(
                &c,
                &[0.2, 1., f32::from(k % 40 < 9), 0., f32::from(k % 40 == 20)],
            );
        }
        s.position
    };
    assert_eq!(tape("mario", true), tape("mario", false));
    assert_ne!(tape("luigi", true), tape("luigi", false));
}

#[test]
fn the_rule_belongs_to_the_galaxy_profile() {
    let mut value = serde_json::to_value(&arena("luigi", true).level).unwrap();
    value["physics_profile"] = json!("mario64");
    let level: Result<Level, _> = serde_json::from_value(value);
    assert!(level.is_err() || CompiledLevel::new(level.unwrap(), "").is_err());
}
