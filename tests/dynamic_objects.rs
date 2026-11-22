//! Seesaws, returning elevators, falling carpets, respawning donuts, toggle switches, poles,
//! flame jets and hearts (the mechanics Rainbow Ride needs).
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State, BODY_RADIUS},
};
use serde_json::{json, Value};

fn level(extra: Value, spawn: [f32; 3]) -> CompiledLevel {
    let mut value = json!({
        "schema_version": 1, "id": "dynamic", "name": "Dynamic objects",
        "spawn": {"position": spawn}, "bounds": {"min": [-100, -200, -100], "max": [100, 100, 100]}
    });
    for (key, entry) in extra.as_object().unwrap() {
        value[key] = entry.clone();
    }
    let level: Level = serde_json::from_value(value).unwrap();
    level.validate().unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn run(state: &mut State, c: &CompiledLevel, steps: usize, action: [f32; 5]) {
    for _ in 0..steps {
        state.step(c, &action);
    }
}

fn square(half: f32) -> Value {
    json!([
        [-half, 0, -half],
        [half, 0, -half],
        [half, 0, half],
        [-half, 0, half]
    ])
}

fn floor(y: f32, half: f32) -> Value {
    json!({"id": "ground", "position": [0, y, 0], "vertices": square(half), "triangles": [[0, 2, 1], [0, 3, 2]]})
}

#[test]
fn a_seesaw_tilts_towards_the_character_and_stays_level_when_nobody_is_on_it() {
    // Long axis along local +Z (yaw 0): standing towards +Z tilts the +Z end down.
    let c = level(
        json!({"meshes": [{"id": "seesaw", "vertices": [[-3, 0, -8], [3, 0, -8], [3, 0, 8], [-3, 0, 8]],
        "triangles": [[0, 2, 1], [0, 3, 2]], "motion": {"kind": "seesaw", "axis": [1, 0, 0], "speed": 0}}]}),
        [0.0, 0.5, 5.0],
    );
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 20, [0.0; 5]);
    assert!(state.grounded);
    run(&mut state, &c, 40, [0.0; 5]);
    let pose = state.json(&c)["mesh_poses"]["seesaw"]["rotation"].clone();
    // the x component of the quaternion is sin(pitch / 2): the pitch grew while someone stands towards +Z
    assert!(pose[0].as_f64().unwrap() > 0.01, "tilted: {pose}");
    let mut centre = State::new(&c, 0);
    centre.position = Vec3::new(0.0, 0.5, 0.0);
    run(&mut centre, &c, 60, [0.0; 5]);
    let pose = centre.json(&c)["mesh_poses"]["seesaw"]["rotation"].clone();
    assert!(pose[0].as_f64().unwrap().abs() < 0.01, "level: {pose}");
}

fn lift(extra: Value) -> CompiledLevel {
    let mut motion = json!({"kind": "rotate", "axis": [0, 1, 0], "speed": 0, "path": [[0, 10, 0], [0, 0, 0]],
        "path_speed": 5, "path_once": true, "trigger_delay": 0});
    for (key, entry) in extra.as_object().unwrap() {
        motion[key] = entry.clone();
    }
    level(
        json!({"meshes": [{"id": "lift", "vertices": square(3.0), "triangles": [[0, 2, 1], [0, 3, 2]], "motion": motion},
        floor(-40.0, 60.0)]}),
        [0.0, 10.5, 0.0],
    )
}

fn lift_y(state: &State, c: &CompiledLevel) -> f64 {
    state.json(c)["mesh_poses"]["lift"]["position"][1]
        .as_f64()
        .unwrap()
}

#[test]
fn an_elevator_rides_down_and_comes_back_up_when_vacated() {
    let c = lift(json!({"trigger_return": true}));
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 90, [0.0; 5]); // 3 s: the 10 m trip at 5 m/s takes 2 s
    assert!(
        state.grounded && state.position.y < 1.5,
        "down at {}",
        state.position.y
    );
    state.position = Vec3::new(10.0, -39.0, 0.0);
    run(&mut state, &c, 120, [0.0; 5]);
    assert!(
        (lift_y(&state, &c) - 10.0).abs() < 0.2,
        "back at the top: {}",
        lift_y(&state, &c)
    );
}

#[test]
fn a_carpet_falls_after_its_trip_and_resets_when_left_alone() {
    let c = lift(json!({"fall_gravity": 9.0, "reset_seconds": 3.0}));
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 90, [0.0; 5]);
    assert!(
        lift_y(&state, &c) < -0.5,
        "falling past the end of its path: {}",
        lift_y(&state, &c)
    );
    state.position = Vec3::new(10.0, -39.0, 0.0);
    run(&mut state, &c, 200, [0.0; 5]);
    assert!(
        (lift_y(&state, &c) - 10.0).abs() < 0.01,
        "reset to the start: {}",
        lift_y(&state, &c)
    );
}

#[test]
fn a_collapsed_donut_returns_when_the_character_is_in_range() {
    let c = level(
        json!({"meshes": [
        {"id": "donut", "vertices": square(2.0), "triangles": [[0, 2, 1], [0, 3, 2]], "collapse": {"seconds": 0.5, "respawn": [10.0, 20.0]}},
        floor(-3.0, 90.0)]}),
        [0.0, 0.5, 0.0],
    );
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 40, [0.0; 5]);
    let gone = |s: &State| s.json(&c)["collapsed_meshes"].as_array().unwrap().len();
    assert_eq!(gone(&state), 1);
    state.position = Vec3::new(5.0, -2.5, 0.0);
    run(&mut state, &c, 5, [0.0; 5]);
    assert_eq!(gone(&state), 1, "too close to come back");
    state.position = Vec3::new(15.0, -2.5, 0.0);
    run(&mut state, &c, 5, [0.0; 5]);
    assert_eq!(gone(&state), 0, "back in the 10-20 m ring");
}

#[test]
fn a_toggle_switch_flips_on_each_step_onto_the_pad_and_times_out() {
    let c = level(
        json!({
        "meshes": [{"id": "pad", "vertices": square(3.0), "triangles": [[0, 2, 1], [0, 3, 2]]},
                   {"id": "bridge", "position": [20, 0, 0], "vertices": square(3.0), "triangles": [[0, 2, 1], [0, 3, 2]], "require_signal": "open"}],
        "switch_areas": [{"id": "press", "signal": "pressed", "shape": "cylinder", "position": [0, 0, 0], "size": [1, 1, 1], "radius": 1.0, "mode": "hold", "ground_only": true}],
        "signal_logic": [{"id": "flip", "kind": "toggle", "input": "pressed", "output": "open", "duration": 1.0}]}),
        [0.0, 0.5, 0.0],
    );
    let mut state = State::new(&c, 0);
    let open = |s: &State| s.json(&c)["active_signals"].to_string().contains("open");
    run(&mut state, &c, 10, [0.0; 5]);
    assert!(open(&state), "pressed once: on");
    run(&mut state, &c, 45, [0.0; 5]);
    assert!(
        !open(&state),
        "off after its 1 s timeout while still standing on the pad"
    );
    state.position = Vec3::new(2.5, 0.5, 0.0);
    run(&mut state, &c, 10, [0.0; 5]);
    state.position = Vec3::new(0.0, 0.5, 0.0);
    run(&mut state, &c, 10, [0.0; 5]);
    assert!(open(&state), "pressed again after stepping off: on again");
}

fn pole_level() -> CompiledLevel {
    level(
        json!({"meshes": [{"id": "floor", "vertices": square(30.0), "triangles": [[0, 2, 1], [0, 3, 2]]}],
        "poles": [{"id": "pole", "position": [0, 0, 0], "height": 10}]}),
        [0.5, 3.0, 0.0],
    )
}

#[test]
fn an_airborne_character_grabs_a_pole_climbs_slides_and_kicks_off() {
    let c = pole_level();
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 1, [-1.0, 0.0, 0.0, 0.0, 0.0]);
    run(&mut state, &c, 8, [0.0; 5]);
    assert_eq!(
        state.json(&c)["pole"],
        "pole",
        "grabbed while falling past it"
    );
    let y0 = state.position.y;
    run(&mut state, &c, 30, [0.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(
        state.position.y > y0 + 1.5,
        "climbed {} -> {}",
        y0,
        state.position.y
    );
    assert!(
        state.position.x.abs() < 0.01 && state.position.z.abs() < 0.01,
        "on the axis"
    );
    run(&mut state, &c, 120, [0.0, 1.0, 0.0, 0.0, 0.0]);
    assert!(
        state.position.y <= 9.2,
        "stops at the pole top (height - 1 m): {}",
        state.position.y
    );
    run(&mut state, &c, 20, [0.0, -1.0, 0.0, 0.0, 0.0]);
    assert!(state.position.y < 9.0, "slides down");
    run(&mut state, &c, 1, [0.0, 0.0, 1.0, 0.0, 0.0]);
    assert!(state.json(&c)["pole"].is_null(), "jump lets go");
    assert!(state.velocity.y > 5.0, "with a kick: {:?}", state.velocity);
}

#[test]
fn climbing_anchor_cannot_wind_through_static_moving_or_collapsing_ceilings() {
    for kind in ["box", "static", "moving", "collapse"] {
        let mut value = json!({
            "meshes": [floor(0.0, 30.0)],
            "poles": [{"id": "pole", "position": [0, 0, 0], "height": 10}]
        });
        let ceiling_y = if kind == "box" {
            value["platforms"] = json!([
                {"id": "ceiling", "position": [0, 5, 0], "size": [6, 0.5, 6]}
            ]);
            4.75
        } else {
            let mut ceiling = json!({
                "id": "ceiling", "position": [0, 5, 0], "vertices": square(3.0),
                "triangles": [[0, 1, 2], [0, 2, 3]]
            });
            if kind == "moving" {
                ceiling["motion"] = json!({"kind": "rotate", "axis": [0, 1, 0], "speed": 0.1});
            } else if kind == "collapse" {
                ceiling["collapse"] = json!({"seconds": 1.0});
            }
            value["meshes"].as_array_mut().unwrap().push(ceiling);
            5.0
        };
        let c = level(value, [0.5, 3.0, 0.0]);
        let mut state = State::new(&c, 0);
        run(&mut state, &c, 1, [-1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(state.json(&c)["pole"], "pole");
        for _ in 0..180 {
            state.step(&c, &[0.0, 1.0, 0.0, 0.0, 0.0]);
            assert!(
                state.position.y <= ceiling_y - BODY_RADIUS + 0.02,
                "{kind}: {:?}",
                state.position
            );
        }
        let mut restored = state.clone();
        for _ in 0..60 {
            let action = [0.0, 1.0, 0.0, 0.0, 0.0];
            state.step(&c, &action);
            restored.step(&c, &action);
            assert_eq!(state.json(&c), restored.json(&c));
            assert!(
                state.position.y <= ceiling_y - BODY_RADIUS + 0.02,
                "{kind}: {:?}",
                state.position
            );
        }
    }
}

#[test]
fn a_pole_slide_ends_on_the_floor_and_a_walking_character_does_not_grab() {
    let c = pole_level();
    let mut walker = State::new(&c, 0);
    walker.position = Vec3::new(3.0, 0.5, 0.0);
    run(&mut walker, &c, 10, [0.0; 5]);
    run(&mut walker, &c, 30, [-1.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(
        walker.json(&c)["pole"].is_null(),
        "walking into a pole does not grab it"
    );
    let mut slider = State::new(&c, 0);
    slider.position = Vec3::new(0.0, 4.0, 0.0);
    run(&mut slider, &c, 2, [0.0; 5]);
    assert_eq!(slider.json(&c)["pole"], "pole");
    run(&mut slider, &c, 90, [0.0, -1.0, 0.0, 0.0, 0.0]);
    assert!(slider.json(&c)["pole"].is_null(), "slid off the bottom");
}

fn jet_level(spawn: [f32; 3]) -> CompiledLevel {
    level(
        json!({"meshes": [floor(0.0, 40.0)], "hazards": [{"id": "jet", "kind": "flame_jet", "position": [0, 0.5, 0], "size": [1, 1, 1],
        "flame_jet": {"range": 10.0, "trigger_distance": 12.0, "radius": 0.5}}]}),
        spawn,
    )
}

#[test]
fn a_flame_jet_waits_for_the_character_then_burns_along_its_axis() {
    let c = jet_level([0.0, 0.5, 8.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 30, [0.0; 5]);
    assert!(
        state.health < 8,
        "burnt in front of the jet: {}",
        state.health
    );
    let c = jet_level([-8.0, 0.5, 0.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 60, [0.0; 5]);
    assert_eq!(state.health, 8, "the jet is a line, not an area");
    let c = jet_level([0.0, 0.5, 30.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 90, [0.0; 5]);
    assert_eq!(
        state.health, 8,
        "out of the trigger distance it never starts"
    );
}

#[test]
fn a_recovery_heart_heals_over_time_while_touched() {
    let c = level(
        json!({"meshes": [{"id": "floor", "vertices": square(30.0), "triangles": [[0, 2, 1], [0, 3, 2]]}],
        "hearts": [{"id": "heart", "position": [0, 0.5, 0]}]}),
        [0.0, 0.5, 0.0],
    );
    let mut state = State::new(&c, 0);
    state.health = 3;
    run(&mut state, &c, 30, [0.0; 5]);
    assert_eq!(state.health, 3, "one second is less than one spin");
    run(&mut state, &c, 120, [0.0; 5]);
    assert!(
        state.health >= 4 && state.health < 8,
        "healed gradually: {}",
        state.health
    );
}

#[test]
fn invalid_new_settings_are_rejected() {
    let bad: Vec<Value> = vec![
        json!({"poles": [{"id": "p", "position": [0, 0, 0], "height": -1}]}),
        json!({"hearts": [{"id": "h", "position": [0, 0, 0], "radius": 0}]}),
        json!({"hazards": [{"id": "j", "kind": "flame_jet", "position": [0, 0, 0]}]}),
        json!({"meshes": [{"id": "m", "vertices": square(1.0), "triangles": [[0, 1, 2]],
            "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0, "trigger_return": true}}]}),
        json!({"meshes": [{"id": "m", "vertices": square(1.0), "triangles": [[0, 1, 2]], "collapse": {"seconds": 1, "respawn": [20, 10]}}]}),
        json!({"meshes": [{"id": "m", "vertices": square(1.0), "triangles": [[0, 1, 2]],
            "motion": {"kind": "seesaw", "axis": [1, 0, 0], "speed": 0, "path": [[0, 0, 0], [1, 0, 0]], "path_speed": 1}}]}),
    ];
    for extra in bad {
        let mut value = json!({"schema_version": 1, "id": "bad", "name": "Bad", "spawn": {"position": [0, 1, 0]},
            "bounds": {"min": [-10, -10, -10], "max": [10, 10, 10]}});
        for (key, entry) in extra.as_object().unwrap() {
            value[key] = entry.clone();
        }
        let level: Level = serde_json::from_value(value).unwrap();
        assert!(level.validate().is_err(), "{extra}");
    }
}

#[test]
fn a_flame_jet_can_point_up_like_a_lava_geyser() {
    let geyser = |spawn: [f32; 3]| {
        level(
            json!({"meshes": [floor(0.0, 40.0)], "hazards": [{"id": "geyser", "kind": "flame_jet", "position": [0, 0.0, 0], "size": [1, 1, 1],
                "flame_jet": {"range": 12.0, "trigger_distance": 30.0, "radius": 0.8, "direction": [0, 1, 0]}}]}),
            spawn,
        )
    };
    // standing on the vent is inside the jet; standing 4 m to the side is not
    let c = geyser([0.0, 0.5, 0.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 30, [0.0; 5]);
    assert!(state.health < 8, "burnt on the vent: {}", state.health);
    let c = geyser([4.0, 0.5, 0.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 60, [0.0; 5]);
    assert_eq!(state.health, 8);
}

fn assembly_level(timer: Option<f32>, spawn: [f32; 3]) -> CompiledLevel {
    let mut assembly = json!({"home_offset": [0, 10, 10], "search_distance": 6.0});
    if let Some(t) = timer {
        assembly["timer_seconds"] = json!(t);
    }
    level(
        json!({"meshes": [floor(-2.0, 60.0),
            {"id": "part", "position": [0, 0, 0], "vertices": square(2.0), "triangles": [[0, 2, 1], [0, 3, 2]], "assembly": assembly}]}),
        spawn,
    )
}

fn part_y(state: &State, c: &CompiledLevel) -> f64 {
    state.json(c)["mesh_poses"]["part"]["position"][1]
        .as_f64()
        .unwrap()
}

#[test]
fn an_assembly_part_waits_at_home_and_flies_in_when_the_character_comes_near() {
    // far away: the part stays at its home point (10 m up, 10 m back)
    let c = assembly_level(None, [30.0, -1.5, 0.0]);
    let mut far = State::new(&c, 0);
    run(&mut far, &c, 20, [0.0; 5]);
    assert!((part_y(&far, &c) - 10.0).abs() < 1e-3);
    // standing 4 m away (within 6 m): it assembles in 10 frames at 60 Hz and becomes solid
    let c = assembly_level(None, [0.0, -1.5, 4.0]);
    let mut near = State::new(&c, 0);
    run(&mut near, &c, 30, [0.0; 5]);
    assert!(
        part_y(&near, &c).abs() < 1e-3,
        "assembled: {}",
        part_y(&near, &c)
    );
    near.position = glam::Vec3::new(0.0, 0.6, 0.0);
    run(&mut near, &c, 10, [0.0; 5]);
    assert!(near.grounded, "the assembled part is solid");
    // walking away: without a timer it flies back home
    near.position = glam::Vec3::new(30.0, -1.5, 0.0);
    run(&mut near, &c, 30, [0.0; 5]);
    assert!(
        (part_y(&near, &c) - 10.0).abs() < 1e-3,
        "returned: {}",
        part_y(&near, &c)
    );
}

#[test]
fn a_timed_assembly_part_vanishes_for_good() {
    let c = assembly_level(Some(1.0), [0.0, -1.5, 4.0]);
    let mut state = State::new(&c, 0);
    run(&mut state, &c, 20, [0.0; 5]);
    assert!(state.json(&c)["hidden_meshes"]
        .as_array()
        .unwrap()
        .is_empty());
    run(&mut state, &c, 40, [0.0; 5]);
    assert_eq!(
        state.json(&c)["hidden_meshes"][0],
        "part",
        "gone 1 s after assembling"
    );
    state.position = glam::Vec3::new(0.0, 0.6, 0.0);
    run(&mut state, &c, 10, [0.0; 5]);
    assert!(state.position.y < 0.0, "no collision once vanished");
}
