//! `player_physics.random_initial_phase_s`: a run that starts part-way through the clock finds every
//! free-running mesh where a run that waited that long finds it.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn course(span: f32) -> CompiledLevel {
    let square = json!([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]);
    let mesh = |id: &str, x: f32, motion: Value| {
        json!({"id": id, "position": [x, -3, 0], "vertices": square,
               "triangles": [[0, 2, 1], [0, 3, 2]], "motion": motion})
    };
    let turn = json!({"kind": "rotate", "axis": [0, 0, 1], "speed": 0.7});
    let path = json!({"kind": "rotate", "axis": [0, 1, 0], "speed": 0.2, "path": [[0, 0, 0], [6, 0, 0]],
                      "path_speed": 1.5, "path_offset": [0, 0, 0]});
    let mut waiting = turn.clone();
    waiting["trigger_delay"] = json!(0.5);
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "phase", "name": "Start phase", "physics_profile": "galaxy",
        "player_physics": {"random_initial_phase_s": span},
        "spawn": {"position": [0.0, 0.5, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-60.0, -20.0, -30.0], "max": [60.0, 30.0, 30.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [6.0, 1.0, 6.0]}],
        "meshes": [mesh("prism", 10.0, turn), mesh("lift", 20.0, path), mesh("trigger", 40.0, waiting)]
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn pose(c: &CompiledLevel, s: &State, id: &str) -> Vec<f64> {
    let pose = &s.json(c)["mesh_poses"][id];
    ["position", "rotation"]
        .iter()
        .flat_map(|k| pose[*k].as_array().unwrap().clone())
        .map(|v| v.as_f64().unwrap())
        .collect()
}

#[test]
fn a_drawn_start_finds_the_meshes_where_waiting_does() {
    let (drawn, plain) = (course(30.0), course(0.0));
    for seed in [1, 2, 3] {
        let mut s = State::new(&drawn, seed);
        let controls = (s.time * 30.0).round() as usize;
        assert!(controls > 15);
        let mut waited = State::new(&plain, 0);
        for _ in 0..controls {
            waited.step(&plain, &[0.0; 5]);
        }
        for _ in 0..2 {
            for id in ["prism", "lift", "trigger"] {
                for (a, b) in pose(&drawn, &s, id).iter().zip(pose(&plain, &waited, id)) {
                    // The drawn time is not a whole number of controls: 1/60 s apart at most.
                    assert!((a - b).abs() < 0.03, "{id} of seed {seed}: {a} against {b}");
                }
            }
            for _ in 0..40 {
                s.step(&drawn, &[0.0; 5]);
                waited.step(&plain, &[0.0; 5]);
            }
        }
    }
}

#[test]
fn a_mesh_that_waits_for_the_player_is_not_moved_by_the_drawn_start() {
    let (drawn, plain) = (course(30.0), course(0.0));
    let (s, fresh) = (State::new(&drawn, 1), State::new(&plain, 0));
    assert_eq!(pose(&drawn, &s, "trigger"), pose(&plain, &fresh, "trigger"));
    assert_ne!(pose(&drawn, &s, "prism"), pose(&plain, &fresh, "prism"));
    assert_ne!(pose(&drawn, &s, "lift"), pose(&plain, &fresh, "lift"));
}

#[test]
fn seed_zero_and_levels_without_the_option_start_at_zero() {
    let (drawn, plain) = (course(30.0), course(0.0));
    for (c, seed) in [(&drawn, 0), (&plain, 9)] {
        let s = State::new(c, seed);
        assert_eq!(s.time, 0.0);
        assert_eq!(
            pose(c, &s, "prism"),
            pose(&plain, &State::new(&plain, 0), "prism")
        );
    }
}

#[test]
fn a_mesh_behind_a_plane_starts_when_the_player_crosses_it_and_never_stops() {
    let level = |offset: f32, direction: Value| {
        let square = json!([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]);
        let belt = json!({"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0, "path": [[0, 0, 0], [9, 0, 0]],
                          "path_speed": 3.0, "path_loop": true,
                          "activation": {"kind": "beyond", "direction": direction, "offset": offset}});
        let level: Level = serde_json::from_value(json!({
            "schema_version": 1, "id": "plane", "name": "Start plane", "physics_profile": "galaxy",
            "player_physics": {"random_initial_phase_s": 30.0},
            "spawn": {"position": [0.0, 0.5, 0.0]},
            "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
            "bounds": {"min": [-60.0, -20.0, -30.0], "max": [60.0, 30.0, 30.0]},
            "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [40.0, 1.0, 6.0]}],
            "meshes": [{"id": "belt", "position": [30, -3, 0], "vertices": square,
                        "triangles": [[0, 2, 1], [0, 3, 2]], "motion": belt}]
        }))
        .unwrap();
        CompiledLevel::new(level, "")
    };
    assert!(level(2.0, json!([2, 0, 0])).is_err());
    let c = level(2.0, json!([1, 0, 0])).unwrap();
    let mut s = State::new(&c, 5);
    let start = pose(&c, &s, "belt");
    while s.position.x < 2.0 {
        assert_eq!(pose(&c, &s, "belt"), start);
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let mut last = pose(&c, &s, "belt");
    for i in 0..60 {
        // He turns back: the belt goes on.
        s.step(&c, &[-1.0, 0.0, 0.0, 0.0, 0.0]);
        let now = pose(&c, &s, "belt");
        let moved = (now[0] - last[0]).rem_euclid(9.0);
        assert!(
            i == 0 || (moved - 0.1).abs() < 1e-3,
            "{i}: {last:?} {now:?}"
        );
        last = now;
    }
    assert!(s.position.x < 2.0);
}
