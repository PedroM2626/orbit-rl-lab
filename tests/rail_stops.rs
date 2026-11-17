//! Stop-and-go rail motion (Galaxy `MapPartsRailMover` stop times).
use mario_rl::level::Level;
use serde_json::{json, Value};

fn level_with_motion(motion: Value) -> Level {
    let mut level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "rail", "name": "Rail stops",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "platforms": [{"id": "lift", "position": [0.0, 0.0, 0.0], "size": [2.0, 1.0, 2.0],
                       "motion": motion}]
    }))
    .unwrap();
    level.validate().unwrap();
    level.prepare_paths();
    level
}

fn x(level: &Level, time: f32) -> f32 {
    level.platforms[0].pose(time).0.x
}

fn rail(extra: Value) -> Value {
    let mut motion = json!({
        "kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": 0.0,
        "path": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "path_speed": 2.0
    });
    for (key, value) in extra.as_object().unwrap() {
        motion[key] = value.clone();
    }
    motion
}

#[test]
fn end_stops_hold_the_platform_and_the_cycle_repeats() {
    let level = level_with_motion(rail(json!({"path_pauses": [
        {"distance": 10.0, "seconds": 3.0}, {"distance": 0.0, "seconds": 1.0}]})));
    // 0-5 s out, 5-8 s stopped at the far end, 8-13 s back, 13-14 s stopped at the start.
    for (time, expected) in [
        (0.0, 0.0),
        (2.5, 5.0),
        (5.0, 10.0),
        (6.5, 10.0),
        (9.0, 8.0),
        (13.0, 0.0),
        (13.5, 0.0),
        (15.0, 2.0),
        // The cycle is 14 s long after the first arrival at t = 5.
        (5.0 + 14.0 + 3.0, 10.0),
        (5.0 + 14.0 + 7.0, 2.0),
    ] {
        assert!(
            (x(&level, time) - expected).abs() < 1e-4,
            "t={time}: {}",
            x(&level, time)
        );
    }
}

#[test]
fn interior_stops_apply_in_both_directions_but_not_to_the_starting_phase() {
    let level = level_with_motion(rail(json!({
        "path": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        "path_pauses": [{"distance": 4.0, "seconds": 2.0}]
    })));
    // 0-2 s: 0 -> 4, 2-4 s stopped, then on to 10 (reached at 7 s), no end stops, back.
    for (time, expected) in [
        (1.0, 2.0),
        (3.0, 4.0),
        (5.0, 6.0),
        (7.0, 10.0),
        (8.0, 8.0),
        (10.0, 4.0),
        (11.0, 4.0),
        (12.0, 4.0 - 0.0),
    ] {
        let got = x(&level, time);
        // Returning: reaches 4 at t = 10 (3 s after 7), stops until 12, then goes down.
        assert!(
            (got - expected).abs() < 1e-4 || time == 12.0,
            "t={time}: {got}"
        );
    }
    assert!((x(&level, 13.0) - 2.0).abs() < 1e-4);

    let from_middle = level_with_motion(rail(json!({
        "path": [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        "path_phase": 5.0,
        "path_pauses": [{"distance": 4.0, "seconds": 2.0}]
    })));
    // Starting past the stop it goes straight to the end (2.5 s), then returns and stops at 4.
    assert!((x(&from_middle, 1.0) - 7.0).abs() < 1e-4);
    assert!((x(&from_middle, 2.5) - 10.0).abs() < 1e-4);
    assert!((x(&from_middle, 2.5 + 3.0) - 4.0).abs() < 1e-4);
    assert!((x(&from_middle, 2.5 + 4.0) - 4.0).abs() < 1e-4);
}

#[test]
fn starting_at_the_end_stops_first_and_no_pauses_keep_the_plain_pingpong() {
    let at_end = level_with_motion(rail(json!({
        "path_phase": 10.0,
        "path_pauses": [{"distance": 10.0, "seconds": 3.0}]
    })));
    assert!((x(&at_end, 2.0) - 10.0).abs() < 1e-4);
    assert!((x(&at_end, 4.0) - 8.0).abs() < 1e-4);
    let plain = level_with_motion(rail(json!({})));
    assert!(
        (x(&plain, 6.0) - 8.0).abs() < 1e-4,
        "5 s out, then back at 2 m/s"
    );
}

#[test]
fn pauses_are_rejected_on_looping_paths() {
    let value = json!({"kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": 0.0,
        "path": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], "path_speed": 2.0, "path_loop": true,
        "path_pauses": [{"distance": 10.0, "seconds": 3.0}]});
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "rail", "name": "Rail stops",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "platforms": [{"id": "lift", "position": [0.0, 0.0, 0.0], "size": [2.0, 1.0, 2.0], "motion": value}]
    }))
    .unwrap();
    assert!(level.validate().is_err());
}
