//! Editor live reload: progress of an episode survives edits to the level.
use mario_rl::{
    level::Level,
    sim::{Batch, OBS_DIM},
};
use serde_json::{json, Value};

fn document(coins: usize, floor_y: f32) -> Value {
    let collectibles: Vec<Value> = (0..coins)
        .map(|i| json!({"id": format!("coin{i}"), "kind": "coin", "position": [i as f32 * 2.0 + 1.0, floor_y + 1.1, 0.0]}))
        .collect();
    json!({
        "schema_version": 1, "id": "live", "name": "Live reload fixture",
        "spawn": {"position": [0, floor_y + 1.05, 0]}, "bounds": {"min": [-100, -20, -100], "max": [100, 100, 100]},
        "platforms": [{"id": "floor", "position": [0, floor_y, 0], "size": [100, 1, 100],
                       "motion": {"kind": "ping_pong", "axis": [1, 0, 0], "speed": 1, "amplitude": 2}}],
        "collectibles": collectibles
    })
}
fn level(coins: usize, floor_y: f32) -> Level {
    serde_json::from_value(document(coins, floor_y)).unwrap()
}
fn run(batch: &mut Batch, actions: [f32; 5], times: usize) {
    let n = batch.states.len();
    let (mut obs, mut reward) = (vec![0.; n * OBS_DIM], vec![0.; n]);
    let (mut terminated, mut truncated) = (vec![0; n], vec![0; n]);
    for _ in 0..times {
        batch.step(
            &actions.repeat(n),
            &mut obs,
            &mut reward,
            &mut terminated,
            &mut truncated,
        );
    }
}

#[test]
fn adopt_carries_progress_into_an_edited_level() {
    let mut old = Batch::new(level(3, 0.0), "", 1, 7).unwrap();
    run(&mut old, [1., 0., 0., 0., 0.], 40);
    let before = &old.states[0];
    let (position, time, steps, coins) = (before.position, before.time, before.steps, before.coins);
    assert!(coins > 0, "the fixture should collect a coin on the way");

    // The edit moves the floor up a little: same object counts, different geometry.
    let mut edited = Batch::new(level(3, 0.3), "", 1, 7).unwrap();
    let snapshot = old.snapshot(0).unwrap();
    edited.adopt(0, &snapshot).unwrap();
    let after = &edited.states[0];
    assert_eq!(after.position, position);
    assert_eq!((after.time, after.steps, after.coins), (time, steps, coins));
    assert_eq!(
        after.collected, old.states[0].collected,
        "unchanged tables carry over"
    );

    // The adopted episode keeps running on the edited geometry.
    run(&mut edited, [1., 0., 0., 0., 0.], 10);
    assert!(edited.states[0].steps == steps + 10);
}

#[test]
fn adopt_resets_tables_whose_object_count_changed() {
    let mut old = Batch::new(level(3, 0.0), "", 1, 7).unwrap();
    run(&mut old, [1., 0., 0., 0., 0.], 40);
    let snapshot = old.snapshot(0).unwrap();
    // A coin was deleted: indices no longer line up, so collection state restarts
    // instead of being applied to the wrong coins. The player still carries over.
    let mut edited = Batch::new(level(2, 0.0), "", 1, 7).unwrap();
    edited.adopt(0, &snapshot).unwrap();
    assert_eq!(edited.states[0].position, old.states[0].position);
    assert_eq!(edited.states[0].collected, vec![false, false]);
}

#[test]
fn adopt_rejects_a_bad_index_and_leaves_the_batch_untouched() {
    let old = Batch::new(level(1, 0.0), "", 1, 1).unwrap();
    let snapshot = old.snapshot(0).unwrap();
    let mut edited = Batch::new(level(1, 0.0), "", 1, 1).unwrap();
    let position = edited.states[0].position;
    assert!(edited.adopt(3, &snapshot).is_err());
    assert_eq!(edited.states[0].position, position);
}
