//! Super Mario 64's own Mario (`player_physics.n64_body`), with figures measured in libsm64.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const START: f32 = 0.45;

/// A box of whole units, seen from outside.
fn block(id: &str, position: [f32; 3], half: [f32; 3]) -> Value {
    let corner = |i: usize| {
        let side = |bit: usize, axis: usize| {
            if i >> bit & 1 == 1 {
                half[axis]
            } else {
                -half[axis]
            }
        };
        json!([side(0, 0), side(1, 1), side(2, 2)])
    };
    json!({"id":id,"position":position,"vertices":(0..8).map(corner).collect::<Vec<_>>(),
        "triangles":[[2,6,7],[2,7,3],[0,1,5],[0,5,4],[4,5,7],[4,7,6],[0,2,3],[0,3,1],[1,3,7],[1,7,5],[0,4,6],[0,6,2]],
        "surfaces":vec!["SURFACE_DEFAULT";12]})
}
fn fixture() -> Value {
    json!({"schema_version":1,"id":"n64","name":"Mario 64","physics_profile":"mario64",
        "spawn":{"position":[0,START,0]},"gravity":{"mode":"uniform","vector":[0,-36,0]},
        "bounds":{"min":[-100,-50,-100],"max":[100,100,100]},"max_steps":100000,
        "meshes":[block("ground",[0.,-1.,0.],[60.,1.,60.])],
        "player_physics":{"n64_body":true}})
}
fn compile(level: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").unwrap()
}
fn settled(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..60 {
        s.step(c, &[0.; 5]);
    }
    assert!(s.grounded);
    s
}

#[test]
fn jumps_rise_as_measured_in_libsm64() {
    let c = compile(fixture());
    let rest = settled(&c);
    assert!(
        (rest.position.y - START).abs() < 1e-4,
        "{}",
        rest.position.y
    );
    for (held, rise, landing) in [(1, 0.965, 12), (30, 2.420, 22)] {
        let mut s = rest.clone();
        let (mut apex, mut controls) = (0f32, 0);
        while controls == 0 || !s.grounded && controls < 40 {
            let jump = if controls < held { 1. } else { 0. };
            s.step(&c, &[0., 0., jump, 0., 0.]);
            apex = apex.max(s.position.y - rest.position.y);
            controls += 1;
        }
        assert!((apex - rise).abs() < 1e-3, "{held}: {apex}");
        assert_eq!(controls, landing, "{held}");
    }
}

#[test]
fn a_side_flip_leaves_the_turn_and_a_run_ends_at_full_speed() {
    let c = compile(fixture());
    let mut s = settled(&c);
    for _ in 0..90 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    // 32 units a frame, from which he drops one at a time.
    assert!(
        s.velocity.x > 9.3 && s.velocity.x < 9.61,
        "{:?}",
        s.velocity
    );
    s.step(&c, &[-1., 0., 0., 0., 0.]);
    s.step(&c, &[-1., 0., 1., 0., 0.]);
    let mut apex = 0f32;
    for _ in 0..40 {
        s.step(&c, &[-1., 0., 0., 0., 0.]);
        apex = apex.max(s.position.y - START);
    }
    assert!((apex - 5.12).abs() < 1e-3, "{apex}");
}

#[test]
fn a_wall_kick_and_a_ledge_follow_the_game() {
    let mut level = fixture();
    level["meshes"]
        .as_array_mut()
        .unwrap()
        .push(block("wall", [6., 5., 0.], [1., 5., 10.]));
    let c = compile(level.clone());
    let mut s = settled(&c);
    let mut kicked = false;
    for control in 0..120 {
        // A run, a jump at the wall and a fresh press on touching it.
        let press = s.grounded && s.position.x > 1.5 || !s.grounded && s.position.x > 4.4;
        s.step(
            &c,
            &[1., 0., (press && control % 2 == 0) as u8 as f32, 0., 0.],
        );
        kicked |= !s.grounded && s.velocity.x < -5. && s.velocity.y > 10.;
    }
    assert!(kicked);

    // A block whose edge a standing jump almost reaches: he hangs from it and climbs.
    level["meshes"][1] = block("ledge", [6., 1.5, 0.], [1., 1.5, 10.]);
    let c = compile(level);
    let mut s = settled(&c);
    for _ in 0..200 {
        let jump = s.position.x > 4. && s.position.x < 5.2;
        s.step(
            &c,
            &[
                (s.position.x < 5.6) as u8 as f32,
                0.,
                jump as u8 as f32,
                0.,
                0.,
            ],
        );
        if s.grounded && s.position.y > 3. {
            break;
        }
    }
    assert!((s.position.y - 3. - START).abs() < 1e-3, "{:?}", s.position);
}

#[test]
fn he_climbs_a_pole_and_jumps_off_it() {
    let mut level = fixture();
    level["poles"] = json!([{"id":"pole","position":[3,0,0],"height":8.6,"radius":0.8}]);
    let c = compile(level);
    let mut s = settled(&c);
    for control in 0..60 {
        s.step(
            &c,
            &[
                (control > 0) as u8 as f32,
                0.,
                (control > 5) as u8 as f32,
                0.,
                0.,
            ],
        );
    }
    assert!(
        (s.position.x - 3.).abs() < 1e-3 && !s.grounded,
        "{:?}",
        s.position
    );
    // On the pole the stick's own up and down climb.
    for _ in 0..400 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
    }
    let top = s.position.y;
    assert!(top > 8.6 - 1. && top < 8.6 + 1.5 + START, "{top}");
    for _ in 0..3 {
        s.step(&c, &[0.; 5]);
    }
    for _ in 0..200 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
        if s.grounded {
            break;
        }
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded && s.position.z.abs() > 1., "{:?}", s.position);
}

#[test]
fn a_copied_state_repeats_the_same_run() {
    let c = compile(fixture());
    let mut s = settled(&c);
    let action = |i: i32| {
        let turn = (i / 17) as f32;
        [
            turn.cos(),
            turn.sin(),
            (i % 11 < 4) as u8 as f32,
            (i % 37 < 2) as u8 as f32,
            (i % 23 == 0) as u8 as f32,
        ]
    };
    for i in 0..100 {
        s.step(&c, &action(i));
    }
    let mut copy = s.clone();
    for i in 100..400 {
        s.step(&c, &action(i));
        copy.step(&c, &action(i));
        assert_eq!(s.position, copy.position, "{i}");
    }
}

#[test]
fn it_replaces_the_approximations_and_needs_meshes() {
    let check = |level: Value| {
        serde_json::from_value::<Level>(level)
            .unwrap()
            .validate()
            .is_ok()
    };
    assert!(check(fixture()));
    for rule in [
        "n64_walking",
        "n64_turnaround_motion",
        "n64_lava_boost",
        "n64_slope_sliding",
    ] {
        let mut level = fixture();
        level["player_physics"][rule] = json!(true);
        assert!(!check(level), "{rule}");
    }
    let mut level = fixture();
    level["platforms"] = json!([{"id":"box","position":[0,5,0],"size":[1,1,1]}]);
    assert!(!check(level));
    let mut level = fixture();
    level["player_physics"] = json!({"n64_like_libsm64":true});
    assert!(!check(level));
}

#[test]
fn n64_body_small_bully_knocks_back_without_damage() {
    let mut level = fixture();
    level["enemies"] = json!([{
        "id": "bully_1",
        "kind": "sm64_bully",
        "position": [2.2, 0.0, 0.0],
        "radius": 0.73,
        "patrol": [],
        "speed": 0.0,
        "health": 1,
        "sm64_bully": {"yaw": 0.0, "unit_scale": 0.01}
    }]);
    let c = compile(level);
    let mut s = settled(&c);
    let hp_before = s.health;
    let mut pushed_back = false;
    let mut bully_kb = false;
    for _ in 0..40 {
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
        let j = s.json(&c);
        if j["sm64_bullies"]["bully_1"]["action"] == "knockback" {
            bully_kb = true;
        }
        if bully_kb && s.velocity.x < -1.0 {
            pushed_back = true;
            break;
        }
    }
    assert!(
        bully_kb,
        "SmallBully must enter knockback on contact under n64_body"
    );
    assert!(
        pushed_back,
        "INTERACT_BULLY under n64_body must knock Mario backward"
    );
    assert_eq!(
        s.health, hp_before,
        "SmallBully knockback must not deal health damage"
    );
}
