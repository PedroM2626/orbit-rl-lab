//! Standing, landing, bumping into walls and turning in Super Mario Galaxy
//! (`galaxy_foot.stance`, `galaxy_jump.landing_stick`, `galaxy_walk.turn`).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const RUN: [f32; 5] = [1., 0., 0., 0., 0.];
const REST: [f32; 5] = [0.; 5];

/// A floor that ends at x = 6 and a wall with its face at z = 3.
fn arena(change: impl Fn(&mut Value)) -> CompiledLevel {
    let mut physics = json!({
        "galaxy_foot": {"stance": {}},
        "galaxy_air": {"frame_law": {}}, "galaxy_jump": {"landing_stick": 0.9},
        "galaxy_shake": true, "galaxy_wall": {}, "terminal_speed": 21.0,
        "air_gravity_scale": 32.4 / 28.0,
        "stationary_jump_response": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                                     "release_multiplier": 2.0},
        "running_jump_response": {
            "vertical": {"launch_speed": 13.2, "gravity_scale": 32.4 / 28.0,
                         "release_multiplier": 2.0},
            "drive_acceleration": 3.87, "drive_drag": 0.0, "release_drive_frames": 2,
            "coast_frames": 10, "release_speed_multiplier": 0.98, "apex_boost": 1.09,
            "descent_rate": 0.04, "descent_target": 3.93, "release_deceleration": 0.153},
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
                "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98], "stick_delay_frames": 1,
                "turn": {}}
        }
    });
    change(&mut physics);
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "stance", "name": "Stance",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.5, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "platforms": [
            {"id": "floor", "position": [-24.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
        "meshes": [{"id": "wall", "vertices": [[-54, -1, 3], [6, -1, 3], [6, 9, 3], [-54, 9, 3]],
                    "triangles": [[0, 2, 1], [0, 3, 2]]}],
        "player_physics": physics
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}
fn standing(c: &CompiledLevel, x: f32) -> State {
    let mut s = State::new(c, 0);
    s.position.x = x;
    for _ in 0..20 {
        s.step(c, &REST);
    }
    assert!(s.grounded);
    s
}

#[test]
fn one_foot_on_the_floor_holds_a_run() {
    let c = arena(|_| ());
    let mut s = standing(&c, -10.0);
    let mut last = 0.0;
    for _ in 0..120 {
        s.step(&c, &RUN);
        if !s.grounded {
            break;
        }
        last = s.position.x;
    }
    // The two rays behind him are 0.25 m back.
    assert!(!s.grounded && (6.0..6.55).contains(&last), "{last}");
}

#[test]
fn he_slips_off_an_edge_he_stands_on() {
    let c = arena(|_| ());
    let mut s = standing(&c, 0.0);
    s.position.x = 6.1;
    let mut controls = 0;
    while s.grounded && controls < 60 {
        s.step(&c, &REST);
        controls += 1;
    }
    assert!(!s.grounded, "he stays at {}", s.position.x);
}

#[test]
fn a_landing_with_the_stick_let_go_stops() {
    let speed = |stick: [f32; 5]| {
        let c = arena(|_| ());
        let mut s = standing(&c, -50.0);
        for _ in 0..40 {
            s.step(&c, &RUN);
        }
        // The third jump of a row stops him unless the stick is still held.
        for jump in 1..=3 {
            s.step(&c, &[1., 0., 1., 0., 0.]);
            assert!(!s.grounded);
            let held = if jump == 3 { stick } else { RUN };
            for _ in 0..90 {
                s.step(&c, &held);
                if s.grounded {
                    break;
                }
            }
            assert!(s.grounded);
        }
        s.step(&c, &stick);
        s.velocity.length()
    };
    assert!(speed(RUN) > 4.0, "{}", speed(RUN));
    assert!(speed(REST) < 1.0, "{}", speed(REST));
}

#[test]
fn a_run_square_into_a_wall_stops_dead() {
    let c = arena(|_| ());
    let mut s = standing(&c, -20.0);
    for _ in 0..60 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
    }
    // The sphere of his body, 0.6 m wide, meets the wall.
    let gap = 3.0 - s.position.z;
    assert!((gap - 0.6).abs() < 0.05, "{gap}");
    assert!(s.velocity.length() < 0.8, "{}", s.velocity);
}

#[test]
fn a_stick_into_a_wall_does_not_run_along_it() {
    let c = arena(|_| ());
    let mut s = standing(&c, -30.0);
    for _ in 0..40 {
        s.step(&c, &RUN);
    }
    // On the way to the wall, then along it with the stick still into it.
    for _ in 0..45 {
        s.step(&c, &[0.24, 0.97, 0., 0., 0.]);
    }
    assert!(s.position.z > 2.3, "{}", s.position);
    let start = s.position.x;
    for _ in 0..30 {
        s.step(&c, &[0.24, 0.97, 0., 0., 0.]);
    }
    let along = s.position.x - start;
    assert!((0.0..1.0).contains(&along), "{along} m in a second");
}

#[test]
fn a_run_turns_with_the_steps_of_the_game() {
    let c = arena(|_| ());
    let mut s = standing(&c, -20.0);
    for _ in 0..40 {
        s.step(&c, &RUN);
    }
    // A hair ahead of square to his front: from there on he turns on the spot.
    const AHEAD: [f32; 5] = [0.02, 1., 0., 0., 0.];
    let before = s.velocity;
    s.step(&c, &AHEAD);
    // The controller is read in the second frame, and a straight run turns one frame later.
    assert!(before.angle_between(s.velocity) < 0.004);
    s.step(&c, &AHEAD);
    // 0.15 rad a frame by the root of its count in 15.
    let expected = 0.15 * ((1.0f32 / 15.0).sqrt() + (2.0f32 / 15.0).sqrt());
    let turned = before.angle_between(s.velocity);
    assert!((turned - expected).abs() < 0.004, "{turned} {expected}");
}

#[test]
fn bad_settings_are_refused() {
    for path in ["step", "slip_angle", "full_frames"] {
        let mut level = arena(|_| ()).level.clone();
        let walk = level
            .player_physics
            .as_mut()
            .and_then(|p| p.ground_response.as_mut())
            .and_then(|g| g.galaxy_walk.as_mut())
            .unwrap();
        let turn = walk.turn.as_mut().unwrap();
        match path {
            "step" => turn.step = 2.0,
            "slip_angle" => turn.slip_angle = 4.0,
            _ => turn.full_frames = 0,
        }
        assert!(CompiledLevel::new(level, "").is_err(), "{path}");
    }
}

/// The distance to the wall at which a jump along the floor and into it ends.
fn gap_after_a_jump(long: bool) -> f32 {
    // Without the knock-down that a long jump into a wall gives.
    let c = arena(|p| p["galaxy_wall"] = json!({"blown_share": 0.0}));
    let mut s = standing(&c, -45.0);
    s.position.z = -6.0;
    for _ in 0..40 {
        s.step(&c, &[0.9, 0.4, 0., 0., 0.]);
    }
    s.position.z = 1.8;
    s.step(&c, &[0.9, 0.4, 1., long as u8 as f32, 0.]);
    for _ in 0..14 {
        s.step(&c, &[0.9, 0.4, 1., 0., 0.]);
        assert!(!s.grounded);
    }
    3.0 - s.position.z
}

#[test]
fn his_body_is_narrower_through_a_long_jump() {
    let (long, high) = (gap_after_a_jump(true), gap_after_a_jump(false));
    // The wall stops him before the step that would cross it, of up to 6 cm.
    assert!((0.38..0.47).contains(&long), "{long}");
    assert!((high - 0.6).abs() < 0.03, "{high}");
}

/// Falls from 25 m, spins `spin` controls before he pounds, and lands.
fn pounded(c: &CompiledLevel, spin: Option<usize>) -> (State, f32) {
    let mut s = standing(c, -20.0);
    s.position.y += 25.0;
    s.grounded = false;
    for _ in 0..8 {
        s.step(c, &REST);
    }
    if let Some(controls) = spin {
        s.step(c, &[0., 0., 0., 0., 1.]);
        for _ in 1..controls {
            s.step(c, &REST);
        }
    }
    let mut fastest = 0.0_f32;
    for _ in 0..90 {
        s.step(c, &[0., 0., 0., 1., 0.]);
        fastest = fastest.max(-s.velocity.y);
        if s.grounded {
            return (s, fastest);
        }
    }
    panic!("he never lands: {}", s.position);
}
fn pound(p: &mut Value) {
    p["galaxy_moves"] = json!({
        "backflip_delay": 1, "backflip_hold": 8, "backflip_decay": 0.961, "long_jump_lag": 0.195,
        "long_jump_lag_forward": 0.082, "long_jump_rise_gain": 0.126, "long_jump_fall_loss": 0.108,
        "pound_press_speed": 5.52, "pound_hang_controls": 7,
        "pound_fall": [3.6, 17.79, 30.27, 40.83, 49.8, 57.4, 63.9, 69.4, 74.1, 78.1, 81.5, 84.4],
        "pound_fall_frame": 17, "pound_spin_fall_frame": 42});
    p["air_spin_response"] = json!({
        "lift_speed": 7.05, "step": 0.3, "lift_controls": 11, "tail": [3.27, 1.14, -0.78, 0.0],
        "tail_controls": 3, "release_speed": -1.62});
}

#[test]
fn a_pound_falls_past_the_limit_of_other_falls_and_holds_him_on_the_floor() {
    let c = arena(pound);
    // Controls after the landing until the held stick moves him: 18 frames, or 48 after a spin.
    for (spin, still) in [(None, 10), (Some(4), 25)] {
        let (mut s, fastest) = pounded(&c, spin);
        assert!((60.0..99.0).contains(&fastest), "{fastest}");
        let from = s.position;
        let held = (0..60)
            .take_while(|_| {
                s.step(&c, &RUN);
                s.position.distance(from) < 1e-3
            })
            .count();
        assert_eq!(held, still, "{spin:?}");
    }
}

#[test]
fn the_jump_button_ends_the_landing_of_a_pound_from_the_sixth_frame() {
    let c = arena(pound);
    for wait in 1..5 {
        let (mut s, _) = pounded(&c, None);
        for _ in 1..wait {
            s.step(&c, &REST);
        }
        s.step(&c, &[0., 0., 1., 0., 0.]);
        assert_eq!(s.velocity.y > 5.0, wait >= 4, "{wait}: {}", s.velocity);
    }
}

#[test]
fn a_floor_holds_him_up_to_59_degrees() {
    for (degrees, holds) in [(58.0_f32, true), (60.5, false)] {
        let rise = degrees.to_radians().tan() * 40.0;
        let mut level = arena(pound).level.clone();
        level.platforms.clear();
        level.meshes[0].vertices = vec![
            [-40.0, -rise, -30.0].into(),
            [40.0, rise, -30.0].into(),
            [40.0, rise, 30.0].into(),
            [-40.0, -rise, 30.0].into(),
        ];
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        s.position = [0.0, 12.0, 0.0].into();
        s.grounded = false;
        let landed = (0..40).any(|_| {
            s.step(&c, &[0., 0., 0., 1., 0.]);
            s.grounded
        });
        assert_eq!(landed, holds, "{degrees} {}", s.position);
    }
}

#[test]
fn the_back_of_a_face_is_no_floor() {
    // A sheet at a height of 4, facing up or down, and a fall from above it.
    let lands = |up: bool| {
        let mut level = arena(|_| ()).level;
        level.meshes[0].vertices = vec![
            [-20.0, 4.0, -20.0].into(),
            [0.0, 4.0, -20.0].into(),
            [0.0, 4.0, 20.0].into(),
            [-20.0, 4.0, 20.0].into(),
        ];
        if up {
            level.meshes[0].triangles = vec![[0, 2, 1], [0, 3, 2]];
        } else {
            level.meshes[0].triangles = vec![[0, 1, 2], [0, 2, 3]];
        }
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        s.position = [-10.0, 7.0, 0.0].into();
        for _ in 0..90 {
            s.step(&c, &REST);
        }
        assert!(s.grounded);
        s.position.y
    };
    assert!(lands(true) > 4.0, "{}", lands(true));
    assert!(lands(false) < 1.0, "{}", lands(false));
}

#[test]
fn the_high_side_of_a_slope_lands_him_early() {
    // How high above a slope he can be when he lands, and once he has gone down to it.
    let heights = |degrees: f32, ring: bool| {
        let rise = degrees.to_radians().tan();
        let c = arena(|physics| physics["galaxy_foot"]["stance"]["level"] = json!(ring));
        let mut level = c.level.clone();
        level.platforms.clear();
        level.meshes[0].vertices = vec![
            [-40.0, -rise * 40.0, -30.0].into(),
            [40.0, rise * 40.0, -30.0].into(),
            [40.0, rise * 40.0, 30.0].into(),
            [-40.0, -rise * 40.0, 30.0].into(),
        ];
        let c = CompiledLevel::new(level, "").unwrap();
        // Falls from several heights meet the slope at different points of a frame.
        let (mut first, mut last) = (0.0_f32, 0.0_f32);
        for start in 0..20 {
            let mut s = State::new(&c, 0);
            s.position = [0.0, 6.0 + 0.05 * start as f32, 0.0].into();
            s.grounded = false;
            s.facing = [1.0, 0.0, 0.0].into();
            let mut seen = Vec::new();
            for _ in 0..60 {
                s.step(&c, &REST);
                if s.grounded {
                    seen.push(s.position.y - 0.45 - rise * s.position.x);
                }
            }
            first = first.max(seen[0]);
            last = last.max(seen.last().unwrap().abs());
        }
        (first, last)
    };
    // The rays stand in the plane of the slope: half a metre along it, not half a metre away.
    for degrees in [20.0_f32, 30.0, 50.0, 56.0] {
        let (first, last) = heights(degrees, true);
        let highest = 0.3 + 0.5 * degrees.to_radians().sin();
        assert!(first <= highest + 0.01, "{degrees} {first} {highest}");
        assert!(first > highest - 0.15, "{degrees} {first} {highest}");
        assert!(heights(degrees, false).0 <= 0.31, "{degrees}");
        assert!(degrees > 40.0 || last < 0.1, "{degrees} {last}");
    }
    // On a level floor both are the same.
    assert_eq!(heights(0.0, true), heights(0.0, false));
}

#[test]
fn a_very_steep_side_of_a_ridge_does_not_draw_him_down() {
    // The floor ends at x = 6, where a slope goes down from its edge.
    let drop = |degrees: f32| {
        let fall = degrees.to_radians().tan() * 20.0;
        let mut level = arena(|_| ()).level.clone();
        level.meshes[0].vertices = vec![
            [6.0, 0.0, -30.0].into(),
            [26.0, -fall, -30.0].into(),
            [26.0, -fall, 30.0].into(),
            [6.0, 0.0, 30.0].into(),
        ];
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = standing(&c, 0.0);
        s.position.x = 6.1;
        let height = s.position.y;
        s.step(&c, &REST);
        assert!(s.grounded);
        height - s.position.y
    };
    assert!(drop(50.0) > 0.05, "{}", drop(50.0));
    assert!(drop(57.0) < 0.01, "{}", drop(57.0));
}

#[test]
fn he_takes_items_a_metre_from_his_middle() {
    // Thirteen flowers taken in recorded runs of Twisty Trials and 38 passed by: the reach is the
    // item's radius and the metre of the body around a point 0.6 m above his feet.
    let taken = |away: f32, stance: bool| {
        let c = arena(|physics| {
            if !stance {
                physics.as_object_mut().unwrap().remove("galaxy_foot");
            }
        });
        let mut level = c.level.clone();
        let feet = standing(&c, -10.0).position.y - 0.45;
        level.collectibles = serde_json::from_value(json!([
            {"id": "item", "kind": "coin", "radius": 0.75, "position": [-10.0 + away, feet + 0.6, 0.0]}
        ]))
        .unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        standing(&c, -10.0).coins == 1
    };
    assert!(taken(1.7, true) && !taken(1.8, true));
    assert!(taken(1.1, false) && !taken(1.3, false));
}

/// A slope through the origin that rises towards x, and nothing else.
fn slope(degrees: f32) -> CompiledLevel {
    let rise = degrees.to_radians().tan();
    let c = arena(|physics| {
        physics["galaxy_foot"]["stance"]["level"] = json!(true);
        physics["galaxy_foot"]["slope"] = json!({});
    });
    let mut level = c.level.clone();
    level.platforms.clear();
    level.meshes[0].vertices = vec![
        [-40.0, -rise * 40.0, -30.0].into(),
        [40.0, rise * 40.0, -30.0].into(),
        [40.0, rise * 40.0, 30.0].into(),
        [-40.0, -rise * 40.0, 30.0].into(),
    ];
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn after_a_jump_out_of_a_slide_only_the_floor_under_him_lands_him() {
    let degrees = 45.0_f32;
    let c = slope(degrees);
    let height = |s: &State| s.position.y - 0.45 - degrees.to_radians().tan() * s.position.x;
    // The highest he is over the slope in the last control of a flight, for jumps at several
    // points of a slide and for falls from several heights.
    let lands = |mut s: State, wait: usize, jumps: bool| {
        for _ in 0..wait {
            s.step(&c, &REST);
        }
        assert_eq!(s.grounded, jumps);
        let (mut before, mut flew) = (0.0, false);
        for i in 0..120 {
            s.step(&c, &[0., 0., if jumps && i < 4 { 1. } else { 0. }, 0., 0.]);
            if s.grounded && flew {
                return before;
            }
            flew |= !s.grounded;
            before = height(&s);
        }
        panic!("he never landed");
    };
    let placed = |above: f32, grounded: bool| {
        let mut s = State::new(&c, 0);
        s.position = [0.0, 0.45 + above, 0.0].into();
        s.grounded = grounded;
        s.facing = [1.0, 0.0, 0.0].into();
        s
    };
    let jumped = (30..50)
        .map(|wait| lands(placed(0.0, false), wait, true))
        .fold(0.0, f32::max);
    let fell = (0..20)
        .map(|i| lands(placed(2.0 + 0.1 * i as f32, false), 0, false))
        .fold(0.0, f32::max);
    assert!(fell > jumped + 0.1, "{fell} {jumped}");
}

#[test]
fn a_steep_floor_holds_his_body_off_in_the_air() {
    // He falls past the lower edge of a slope, which no ray of his feet can meet.
    let distance = |degrees: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let mut level = slope(degrees).level.clone();
        // The face starts 0.35 m beside him and rises away from him.
        level.meshes[0].vertices = vec![
            [0.35, 0.0, -30.0].into(),
            [0.35 + 9.0 * cos, 9.0 * sin, -30.0].into(),
            [0.35 + 9.0 * cos, 9.0 * sin, 30.0].into(),
            [0.35, 0.0, 30.0].into(),
        ];
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        s.position = [0.0, 1.6, 0.0].into();
        s.grounded = false;
        s.facing = [0.0, 0.0, 1.0].into();
        let mut nearest = f32::MAX;
        for _ in 0..30 {
            s.step(&c, &REST);
            if s.grounded {
                break;
            }
            // The middle of the sphere, 0.7 m above his feet, from the face while it is beside it.
            let (x, y) = (s.position.x - 0.35, s.position.y - 0.45 + 0.7);
            if x * cos + y * sin > 0.0 {
                nearest = nearest.min(y * cos - x * sin);
            }
        }
        nearest
    };
    for degrees in [55.0, 58.0, 65.0] {
        let nearest = distance(degrees);
        assert!(nearest > 0.55, "{degrees} {nearest}");
        assert!(nearest < 1.0, "{degrees} {nearest}");
    }
}
