//! Walls of Super Mario Galaxy (`player_physics.galaxy_wall`). The speeds are the ones of the
//! frame traces, in metres per second (0.6 per unit per frame).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const RIGHT: [f32; 5] = [1., 0., 0., 0., 0.];

/// A tall wall with its face at x = 3.
fn arena(rule: bool) -> CompiledLevel {
    let mut value = json!({
        "schema_version": 1, "id": "wall", "name": "Wall",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.5, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "platforms": [
            {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]},
            {"id": "wall", "position": [4.0, 20.0, 0.0], "size": [2.0, 60.0, 40.0]}],
        "player_physics": {
            "galaxy_air": {"frame_law": {}}, "galaxy_shake": true, "galaxy_jump": {},
            "air_gravity_scale": 32.4 / 28.0,
            "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                                         "release_multiplier": 2.0},
            "air_spin_response": {"lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
                                  "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3,
                                  "release_speed": -1.62}
        }
    });
    if rule {
        value["player_physics"]["galaxy_wall"] = json!({});
    }
    let level: Level = serde_json::from_value(value).unwrap();
    CompiledLevel::new(level, "").unwrap()
}

/// In the air at `x`, moving into the wall.
fn thrown(c: &CompiledLevel, x: f32, rise: f32) -> State {
    let mut s = State::new(c, 0);
    s.position = [x, 15.0, 0.0].into();
    s.velocity = [6.0, rise, 0.0].into();
    s.grounded = false;
    s
}

/// Controls until he hangs still at the wall.
fn stick(c: &CompiledLevel, s: &mut State) -> usize {
    (1..20)
        .find(|_| {
            s.step(c, &RIGHT);
            s.velocity.length() < 1e-3
        })
        .expect("he never sticks")
}

#[test]
fn he_sticks_on_the_way_down_and_then_slides() {
    let c = arena(true);
    let mut s = thrown(&c, 2.0, -1.0);
    stick(&c, &mut s);
    assert!((s.position.x - 2.4).abs() < 0.02, "{}", s.position.x);
    let still = (0..12)
        .take_while(|_| {
            s.step(&c, &RIGHT);
            s.velocity.length() < 1e-3
        })
        .count();
    assert!((6..=8).contains(&still), "{still}");
    // 0.9 of the difference to 14 units per frame is left after every frame.
    for _ in 0..30 {
        s.step(&c, &RIGHT);
    }
    assert!((s.velocity.y + 8.4).abs() < 0.05, "{}", s.velocity.y);
    assert!(s.velocity.x.abs() < 1e-3);
}

#[test]
fn a_wall_jump_leaves_at_the_speed_of_the_game() {
    let c = arena(true);
    let mut s = thrown(&c, 2.0, -1.0);
    stick(&c, &mut s);
    s.step(&c, &RIGHT);
    s.step(&c, &[1., 0., 1., 0., 0.]);
    // 30 units up less the first frame's 1.1, and 13 away from the wall.
    assert!((s.velocity.y - 17.34).abs() < 0.02, "{}", s.velocity.y);
    assert!((s.velocity.x + 7.8).abs() < 0.02, "{}", s.velocity.x);
    // The stick does nothing for 15 frames, and letting go does not cut the jump.
    for control in 1..7 {
        s.step(&c, &RIGHT);
        let rise = 17.34 - 1.32 * control as f32;
        assert!((s.velocity.y - rise).abs() < 0.02, "{}", s.velocity.y);
        assert!((s.velocity.x + 7.8).abs() < 0.02, "{}", s.velocity.x);
    }
    for _ in 0..6 {
        s.step(&c, &RIGHT);
    }
    assert!(s.velocity.x > -7.6, "{}", s.velocity.x);
}

#[test]
fn he_does_not_stick_while_rising_or_with_the_stick_elsewhere() {
    let c = arena(true);
    let mut s = thrown(&c, 2.0, 10.0);
    for _ in 0..4 {
        s.step(&c, &RIGHT);
        assert!(s.velocity.y > 1.0);
    }
    let mut s = thrown(&c, 2.0, -1.0);
    for _ in 0..15 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
    }
    assert!(s.velocity.y < -10.0, "{}", s.velocity.y);
}

#[test]
fn the_stick_pulled_away_lets_go_and_the_same_wall_does_not_hold_him_again() {
    let c = arena(true);
    let mut s = thrown(&c, 2.0, -1.0);
    stick(&c, &mut s);
    // From 165 to 195 frames.
    for _ in 0..19 {
        s.step(&c, &[-1., 0., 0., 0., 0.]);
    }
    assert!(s.position.x < 2.3, "{}", s.position.x);
    for _ in 0..12 {
        s.step(&c, &RIGHT);
    }
    assert!(s.velocity.y < -8.7, "{}", s.velocity.y);
}

#[test]
fn a_spin_next_to_a_wall_throws_him_back() {
    let c = arena(true);
    let mut s = thrown(&c, 2.3, -1.0);
    s.velocity.x = 0.0;
    let mut thrown_up = None;
    for control in 0..12 {
        s.step(&c, &[0., 0., 0., 0., f32::from(control < 2)]);
        if s.velocity.y > 5.0 {
            thrown_up = Some(s.velocity);
            break;
        }
    }
    let v = thrown_up.expect("the spin never hits the wall");
    assert!((6.1..=7.21).contains(&v.y), "{v}");
    assert!((v.x + 2.25).abs() < 0.05, "{v}");
    // Without a wall in reach the spin lifts him as always.
    let mut s = thrown(&c, -5.0, -1.0);
    s.velocity.x = 0.0;
    for control in 0..12 {
        s.step(&c, &[0., 0., 0., 0., f32::from(control < 2)]);
    }
    assert!(
        s.velocity.x.abs() < 0.1 && s.velocity.y > 4.0,
        "{}",
        s.velocity
    );
}

#[test]
fn without_the_rule_nothing_holds_him() {
    let c = arena(false);
    let mut s = thrown(&c, 2.0, -1.0);
    for _ in 0..15 {
        s.step(&c, &RIGHT);
    }
    assert!(s.velocity.y < -10.0);
}
