use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, OBS_DIM},
};
use serde_json::json;

fn level() -> Level {
    serde_json::from_value(json!({
        "schema_version":1,"id":"lift","name":"NormalLift integration",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[{"id":"lift","vertices":[[-4,0,-4],[4,0,-4],[4,0,4],[-4,0,4]],
            "triangles":[[0,2,1],[0,3,2]],
            "motion":{"kind":"ping_pong","axis":[0,1,0],"speed":0,"normal_lift":{"unit_scale":0.01,"nodes":[
                {"position":[0,0,0],"connections":[1],"flags":2048,"pitch":3,"yaw":200,"roll":65535},
                {"position":[8,0,0],"connections":[0],"flags":2048,"pitch":6,"yaw":700,"roll":65535}
            ]}}}]
    })).unwrap()
}
#[test]
fn lift_runs_at_actor_rate_and_carries_its_grounded_rider() {
    let c = CompiledLevel::new(level(), "").unwrap();
    let mut state = State::new(&c, 1);
    let mut observations = [0.0; OBS_DIM];
    for _ in 0..2 {
        state.step(&c, &[0.0; 5]);
    }
    state.observe(&c, &mut observations);
    assert_eq!(observations[57], 0.0);
    for _ in 0..28 {
        state.step(&c, &[0.0; 5]);
    }
    let json = state.json(&c);
    let x = json["mesh_poses"]["lift"]["position"][0].as_f64().unwrap() as f32;
    assert!((x - 26.0 * 0.07).abs() < 0.001, "{x}");
    assert!(state.grounded && !state.done());
    assert!((state.position.x - x).abs() < 0.08);
    state.observe(&c, &mut observations);
    assert!((observations[57] - 0.21).abs() < 1e-6);
    // Keep collision outside the mesh's original bounding sphere as well.
    for _ in 0..170 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(state.grounded && !state.done());
    assert!(state.position.x > 6.0);
}
#[test]
fn exact_snapshot_restores_rail_nodes_pauses_and_rider_latches() {
    let mut batch = Batch::new(level(), "", 1, 7).unwrap();
    let mut obs = vec![0.0; OBS_DIM];
    let mut reward = [0.0];
    let mut term = [0];
    let mut trunc = [0];
    for _ in 0..2 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let snapshot = batch.snapshot(0).unwrap();
    for _ in 0..150 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let end = batch.states[0].json(&batch.compiled);
    batch.restore(&snapshot, None, &mut obs).unwrap();
    for _ in 0..150 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    assert_eq!(batch.states[0].json(&batch.compiled), end);
}
#[test]
fn malformed_and_unsupported_graphs_are_rejected() {
    for invalid in [json!([]), json!([0]), json!([500]), json!([1, 1, 1])] {
        let mut data = serde_json::to_value(level()).unwrap();
        data["meshes"][0]["motion"]["normal_lift"]["nodes"][0]["connections"] = invalid;
        let level: Level = serde_json::from_value(data).unwrap();
        assert!(CompiledLevel::new(level, "").is_err());
    }
    let mut data = serde_json::to_value(level()).unwrap();
    data["meshes"][0]["motion"]["normal_lift"]["nodes"][0]["flags"] = json!(1);
    assert!(CompiledLevel::new(serde_json::from_value(data).unwrap(), "").is_err());
}
