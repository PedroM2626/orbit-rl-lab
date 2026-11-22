use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, OBS_DIM},
};
use serde_json::json;

fn level() -> Level {
    serde_json::from_value(json!({
        "schema_version":1,"id":"rail_block","name":"RailBlock integration",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[{"id":"block","vertices":[[-4,0,-4],[4,0,-4],[4,0,4],[-4,0,4]],
          "triangles":[[0,2,1],[0,3,2]],"motion":{"kind":"ping_pong","axis":[0,1,0],"speed":0,
            "rail_block":{"unit_scale":0.01,"nodes":[
              {"position":[0,0,0],"connections":[1],"flags":0,"pitch":0,"yaw":0,"roll":0,"speed":200},
              {"position":[8,0,0],"connections":[0],"flags":0,"pitch":0,"yaw":0,"roll":0,"speed":700}
            ]}}}]
    })).unwrap()
}
#[test]
fn rail_block_actor_rate_and_full_path_bounds_keep_the_rider_supported() {
    let c = CompiledLevel::new(level(), "").unwrap();
    let mut state = State::new(&c, 1);
    for _ in 0..30 {
        state.step(&c, &[0.0; 5]);
    }
    let data = state.json(&c);
    let x = data["mesh_poses"]["block"]["position"][0].as_f64().unwrap() as f32;
    assert!((x - 29.0 * 0.07).abs() < 0.001, "{x}");
    assert!(state.grounded && !state.done());
    assert!((state.position.x - x).abs() < 0.08);
    for _ in 0..70 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(state.grounded && !state.done());
    assert!(state.position.x > 6.0);
}
#[test]
fn snapshots_restore_hidden_rotation_accumulators_and_leg_velocities() {
    let mut data = serde_json::to_value(level()).unwrap();
    data["meshes"][0]["motion"]["rail_block"]["nodes"][1]["roll"] = json!(90);
    data["spawn"]["position"] = json!([0, 20, 0]);
    let mut batch = Batch::new(serde_json::from_value(data).unwrap(), "", 1, 3).unwrap();
    let (mut obs, mut reward, mut term, mut trunc) = (vec![0.0; OBS_DIM], [0.0], [0], [0]);
    for _ in 0..100 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let snapshot = batch.snapshot(0).unwrap();
    for _ in 0..80 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let expected = batch.states[0].json(&batch.compiled);
    batch.restore(&snapshot, None, &mut obs).unwrap();
    for _ in 0..80 {
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    assert_eq!(expected, batch.states[0].json(&batch.compiled));
    assert_ne!(
        expected["mesh_poses"]["block"]["rotation"],
        json!([0, 0, 0, 1])
    );
}
#[test]
fn conflicting_rail_modes_and_degenerate_segments_are_rejected() {
    for change in [0, 1, 2] {
        let mut data = serde_json::to_value(level()).unwrap();
        let motion = &mut data["meshes"][0]["motion"];
        match change {
            0 => motion["normal_lift"] = motion["rail_block"].clone(),
            1 => motion["rail_block"]["nodes"][1]["position"] = json!([0, 0, 0]),
            _ => motion["rail_block"]["nodes"][0]["flags"] = json!(0x800),
        }
        assert!(CompiledLevel::new(serde_json::from_value(data).unwrap(), "").is_err());
    }
}
