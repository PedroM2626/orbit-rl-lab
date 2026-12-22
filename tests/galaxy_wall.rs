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

/// A long jump towards the wall: the place at the start of each control and whether he stands.
fn long_jump(c: &CompiledLevel, jump_again: Option<usize>) -> Vec<([f32; 3], bool)> {
    let mut s = State::new(c, 0);
    s.position = [-9.0, 0.45, 0.0].into();
    let mut landed = None;
    (0..150)
        .map(|i| {
            let mut keys = RIGHT;
            if (25..27).contains(&i) {
                (keys[2], keys[3]) = (f32::from(i == 26), 1.0);
            }
            if s.grounded && i > 40 && landed.is_none() {
                landed = Some(i);
            }
            if landed.is_some_and(|l| jump_again == Some(i - l)) {
                keys[2] = 1.0;
            }
            s.step(c, &keys);
            (s.position.into(), s.grounded)
        })
        .collect()
}

#[test]
fn a_long_jump_into_a_wall_knocks_him_down_until_he_gets_up() {
    let c = arena(true);
    let run = long_jump(&c, None);
    let hit = (27..60).find(|i| run[*i].0[0] < run[i - 1].0[0]).unwrap();
    let step = |i: usize, axis: usize| run[i].0[axis] - run[i - 1].0[axis];
    // Thrown back at a fifth of the speed: up for two frames, then falling from rest.
    let back = step(hit + 1, 0);
    let share = -back / step(hit - 1, 0);
    assert!((share - 0.2).abs() < 0.015, "{share}");
    for (i, rise) in [(1, -0.01), (2, -0.05), (3, -0.09)] {
        assert!(
            (step(hit + i, 1) - rise).abs() < 0.0015,
            "{i}: {}",
            step(hit + i, 1)
        );
        assert!((step(hit + i, 0) - back).abs() < 1e-4);
    }
    // On the floor he keeps 95% of the speed per frame and the stick does nothing.
    let land = (hit..150).find(|i| run[*i].1).unwrap();
    for (i, (_, stands)) in run.iter().enumerate().take(land + 30).skip(land + 3) {
        let ratio = step(i, 0) / step(i - 1, 0);
        assert!(
            (ratio - 0.9025).abs() < 0.03 || step(i, 0).abs() < 2e-3,
            "{i}: {ratio}"
        );
        assert!(*stands && step(i, 0) <= 0.0);
    }
    // He gets up by himself after 34 or 35 controls and walks to the wall again.
    let up = (land + 20..150).find(|i| step(*i, 0) > 1e-3).unwrap();
    assert!((33..=36).contains(&(up - land)), "{}", up - land);
}

#[test]
fn the_jump_button_gets_him_up_after_fifteen_frames() {
    let c = arena(true);
    let rises = |press: usize| {
        let run = long_jump(&c, Some(press));
        let land = (30..150).find(|i| run[*i].1).unwrap();
        (land + 1..land + 25).find(|i| !run[*i].1).map(|i| i - land)
    };
    assert_eq!(rises(4), None);
    assert!(rises(12).is_some_and(|i| (11..=14).contains(&i)));
}

#[test]
fn a_long_jump_just_below_the_top_of_a_wall_does_not_knock_him_down() {
    // The wall ends lower than the centre of his body.
    let c = arena(true);
    let falls_back = |feet: f32| {
        let mut s = State::new(&c, 0);
        s.position = [-9.0, 0.45, 0.0].into();
        for i in 0..27 {
            let mut keys = RIGHT;
            if i >= 25 {
                (keys[2], keys[3]) = (f32::from(i == 26), 1.0);
            }
            s.step(&c, &keys);
        }
        // The wall's top is at y = 50.
        s.position = [1.9, 50.0 + feet + 0.45, 0.0].into();
        s.velocity.y = -1.0;
        (0..4).any(|_| {
            let x = s.position.x;
            s.step(&c, &RIGHT);
            s.position.x < x - 0.02
        })
    };
    assert!(falls_back(-1.0));
    assert!(!falls_back(-0.2));
}

#[test]
fn a_press_beside_a_wall_that_does_not_hold_him_is_no_wall_jump() {
    let c = arena(true);
    let mut s = thrown(&c, 2.35, -4.0);
    for control in 0..8 {
        // The stick along the wall, a little into it.
        s.step(&c, &[0.2, 1., (control % 2) as f32, 0., 0.]);
        assert!(s.velocity.y < 0.0, "{control}: {}", s.velocity);
    }
    assert!(s.position.x > 2.4, "{}", s.position.x);
}

#[test]
fn a_wall_that_forbids_wall_jumps_does_not_hold_him() {
    for (surface, holds) in [("KCL_GROUP_0", true), ("KCL_NO_WALL_JUMP_0", false)] {
        let mut value = serde_json::to_value(&arena(true).level).unwrap();
        value["platforms"].as_array_mut().unwrap().truncate(1);
        value["meshes"] = json!([{"id": "wall", "surfaces": [surface, surface],
            "vertices": [[3, -1, -20], [3, 50, -20], [3, 50, 20], [3, -1, 20]],
            "triangles": [[0, 2, 1], [0, 3, 2]]}]);
        let level: Level = serde_json::from_value(value).unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = thrown(&c, 2.0, -1.0);
        let held = (0..12).any(|_| {
            s.step(&c, &RIGHT);
            s.velocity.length() < 1e-3
        });
        assert_eq!(held, holds, "{surface}");
    }
}
