//! The optional spin request of the decompilation (`player_physics.galaxy_shake`) in whole runs of
//! the simulator. The detector itself has its own tests in `sim::galaxy_shake`.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State, OBS_DIM},
};
use serde_json::json;

fn level(profile: &str, height: f32, shake: bool) -> Level {
    let mut value = json!({
        "schema_version": 1, "id": "shake", "name": "Shake",
        "physics_profile": profile, "spawn": {"position": [0.0, height, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 190.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
        "player_physics": {"galaxy_shake": shake, "air_gravity_scale": 32.4 / 25.0}
    });
    if profile == "galaxy" {
        value["player_physics"]["air_spin_response"] = json!({
            "lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
            "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.62
        });
    }
    serde_json::from_value(value).unwrap()
}

/// The controls whose vertical speed jumps to a spin's, for a fall with one character per
/// control: S spin, J jump button.
fn lifts(keys: &str, shake: bool) -> Vec<usize> {
    let c = CompiledLevel::new(level("galaxy", 120.0, shake), "").unwrap();
    let mut s = State::new(&c, 0);
    let mut before = 0.0;
    let mut lifts = Vec::new();
    for (i, key) in keys.chars().enumerate() {
        let (jump, spin) = (f32::from(key == 'J'), f32::from(key == 'S'));
        s.step(&c, &[0., 0., jump, 0., spin]);
        assert!(!s.grounded);
        if s.velocity.y > before + 3.0 {
            lifts.push(i);
        }
        before = s.velocity.y;
    }
    lifts
}

#[test]
fn a_lone_press_lifts_on_the_same_control_with_and_without_the_rule() {
    let keys = "..........S.......";
    assert_eq!(lifts(keys, false), [11]);
    assert_eq!(lifts(keys, true), [11]);
}

#[test]
fn the_jump_button_hides_a_press_that_follows_it() {
    let keys = "........J.S.......";
    assert_eq!(lifts(keys, false), [11]);
    assert_ne!(lifts(keys, true), [11]);
}

#[test]
fn a_flight_spins_once_however_often_the_button_goes_down() {
    let keys = "..........".to_owned() + &"S.".repeat(25);
    assert_eq!(lifts(&keys, true), [11]);
}

#[test]
fn a_spin_on_the_floor_makes_the_next_one_wait_for_79_frames() {
    let c = CompiledLevel::new(level("galaxy", 0.55, true), "").unwrap();
    let mut s = State::new(&c, 0);
    let mut waits = Vec::new();
    for i in 0..60 {
        s.step(&c, &[0., 0., 0., 0., f32::from(i == 20)]);
        let mut seen = [0.0; OBS_DIM];
        s.observe(&c, &mut seen);
        waits.push(seen[62]);
    }
    assert!(waits[..21].iter().all(|w| *w == 0.0));
    assert!(waits[21] > 0.95 && waits[21] <= 1.0, "{waits:?}");
    assert!(
        waits[58] > 0.0 && waits[59..].iter().all(|w| *w < 0.05),
        "{waits:?}"
    );
}

#[test]
fn the_rule_belongs_to_the_galaxy_profile() {
    assert!(CompiledLevel::new(level("galaxy", 1.0, true), "").is_ok());
    assert!(CompiledLevel::new(level("mario64_ds", 1.0, true), "").is_err());
}

/// Heights after each control of a fall, with the controller at the phase drawn from `seed`.
fn heights(keys: &str, seed: u64, span: f32) -> Vec<f32> {
    let mut level = level("galaxy", 120.0, true);
    level
        .player_physics
        .as_mut()
        .unwrap()
        .random_initial_phase_s = span;
    let c = CompiledLevel::new(level, "").unwrap();
    let mut s = State::new(&c, seed);
    keys.chars()
        .map(|key| {
            let (jump, spin) = (f32::from(key == 'J'), f32::from(key == 'S'));
            s.step(&c, &[0., 0., jump, 0., spin]);
            s.position.y
        })
        .collect()
}

#[test]
fn a_lift_in_the_second_frame_climbs_midway_between_its_neighbours() {
    let near = |a: &[f32], b: &[f32], e: f32| a.iter().zip(b).all(|(a, b)| (a - b).abs() < e);
    let whole: Vec<_> = (3..20)
        .map(|wait| {
            heights(
                &format!("{}S{}", ".".repeat(wait), ".".repeat(29 - wait)),
                0,
                0.0,
            )
        })
        .collect();
    // The jump button hides the shake for ten frames: a held spin starts when it comes round again.
    let keys = "....JSSSSSSSS".to_owned() + &".".repeat(17);
    let (mut same, mut halves) = (0, 0);
    for seed in 0..40 {
        let run = heights(&keys, seed, 30.0);
        if whole.iter().any(|w| near(&run, w, 0.002)) {
            same += 1;
            continue;
        }
        let between = whole.windows(2).any(|w| {
            let mid: Vec<_> = w[0].iter().zip(&w[1]).map(|(a, b)| 0.5 * (a + b)).collect();
            near(&run, &mid, 0.05)
        });
        assert!(between, "seed {seed}: {run:?}");
        halves += 1;
    }
    assert!(same > 5 && halves > 5, "{same} whole, {halves} half");
}
