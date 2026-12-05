use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, OBS_DIM},
};
use serde_json::{json, Value};

fn document() -> Value {
    json!({"schema_version":1,"id":"cloud","name":"RideCloud integration",
        "physics_profile":"sunshine","spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-50,-100,-50],"max":[50,100,50]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[80,1,80]}],
        "fludd":{"nozzle":"hover","water_max":100,"start_with_spray":true},
        "meshes":[{"id":"cloud","position":[0,0.3,4],
            "vertices":[[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]],
            "triangles":[[0,2,1],[0,3,2]],
            "motion":{"kind":"ping_pong","axis":[0,1,0],"speed":0,
                "ride_cloud":{"unit_scale":0.01,"water_radius":1}}}]})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}
fn scale(s: &State, c: &CompiledLevel) -> f64 {
    s.json(c)["mesh_poses"]["cloud"]["scale"][0]
        .as_f64()
        .unwrap()
}
#[test]
fn water_is_occluded_and_scaled_collision_extends_beyond_original_mesh() {
    for wall in [false, true] {
        let mut v = document();
        if wall {
            v["platforms"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id":"wall","position":[0,2,2],"size":[5,4,0.2]}));
        }
        let c = compile(v);
        let mut s = State::new(&c, 0);
        s.facing = Vec3::Z;
        for _ in 0..280 {
            s.step(&c, &[0., 0., 0., 0., 1.]);
        }
        assert!(s.spraying);
        if wall {
            assert_eq!(scale(&s, &c), 1.0);
            assert_eq!(s.json(&c)["ride_clouds"]["cloud"]["wet_frames"], 0);
        } else {
            assert!(scale(&s, &c) > 2.3);
            s.position = Vec3::new(2., 2., 4.);
            s.velocity = Vec3::ZERO;
            s.grounded = false;
            for _ in 0..20 {
                s.step(&c, &[0.; 5]);
            }
            assert!(s.grounded && s.position.y > 0.5, "{:?}", s.position);
            assert!(
                s.json(&c)["ride_clouds"]["cloud"]["cushion"]
                    .as_f64()
                    .unwrap()
                    > 0.
            );
        }
    }
}
#[test]
fn upward_pass_through_then_descending_landing_carries_cushion() {
    let mut v = document();
    v["meshes"][0]["position"] = json!([0, 2, 0]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(0., 1.8, 0.);
    s.velocity = Vec3::Y * 10.;
    s.grounded = false;
    s.step(&c, &[0.; 5]);
    assert!(s.position.y > 2.0 && s.velocity.y > 0., "{:?}", s.position);
    for _ in 0..50 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded && s.position.y > 1.6, "{:?}", s.position);
    assert!(
        s.json(&c)["mesh_poses"]["cloud"]["position"][1]
            .as_f64()
            .unwrap()
            < 2.0
    );
}
#[test]
fn snapshot_replays_wet_counter_growth_and_cushion_exactly() {
    let mut b = Batch::new(serde_json::from_value(document()).unwrap(), "", 1, 7).unwrap();
    let mut obs = vec![0.; OBS_DIM];
    let mut reward = [0.];
    let mut term = [0];
    let mut trunc = [0];
    for _ in 0..30 {
        b.step(
            &[0., 0., 0., 0., 1.],
            &mut obs,
            &mut reward,
            &mut term,
            &mut trunc,
        );
    }
    let snapshot = b.snapshot(0).unwrap();
    for _ in 0..90 {
        b.step(&[0.; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let end = b.states[0].json(&b.compiled);
    b.restore(&snapshot, None, &mut obs).unwrap();
    for _ in 0..90 {
        b.step(&[0.; 5], &mut obs, &mut reward, &mut term, &mut trunc);
    }
    assert_eq!(b.states[0].json(&b.compiled), end);
}
#[test]
fn malformed_splines_and_mixed_motion_are_rejected() {
    for bad in [
        json!({"spline":true}),
        json!({"water_radius":0}),
        json!({"unit_scale":-1}),
    ] {
        let mut v = document();
        for (key, value) in bad.as_object().unwrap() {
            v["meshes"][0]["motion"]["ride_cloud"][key] = value.clone();
        }
        assert!(CompiledLevel::new(serde_json::from_value(v).unwrap(), "").is_err());
    }
    let mut v = document();
    v["meshes"][0]["motion"]["path"] = json!([[0, 0, 0], [0, 1, 0]]);
    assert!(CompiledLevel::new(serde_json::from_value(v).unwrap(), "").is_err());
}

#[test]
fn imported_clouds_cover_linear_spline_and_dummy_graphs() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/sms_coro_ex6_original.json");
    if !path.exists() {
        return;
    }
    let level: Level = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let c = CompiledLevel::new(level, "collect").unwrap();
    let mut s = State::new(&c, 0);
    let start = s.json(&c);
    let clouds = start["ride_clouds"].as_object().unwrap();
    assert_eq!(clouds.len(), 15);
    for _ in 0..1800 {
        // Isolate imported actors; this is not a course traversal.
        // Retain actor state while keeping the player alive at the spawn.
        s.position = c.level.spawn.position;
        s.velocity = Vec3::ZERO;
        s.terminated = false;
        s.truncated = false;
        s.health = 8;
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.steps, 1800);
    let end = s.json(&c);
    let mut moving = 0;
    for id in clouds.keys() {
        let first = &start["mesh_poses"][id]["position"];
        let last = &end["mesh_poses"][id]["position"];
        if first != last {
            moving += 1;
        }
        for value in last.as_array().unwrap() {
            assert!(value.as_f64().unwrap().is_finite());
        }
    }
    assert_eq!(moving, 8);
}

#[test]
fn walking_up_a_cloud_slope_keeps_ground_contact() {
    let mut v = document();
    v["spawn"]["position"] = json!([0, 5.577, 0]);
    v["meshes"][0]["position"] = json!([0, 5, 0]);
    v["meshes"][0]["vertices"] = json!([[-10, -8, -4], [10, 8, -4], [10, 8, 4], [-10, -8, 4]]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..80 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded);
    let before = s.position;
    let mut unsupported = 0;
    for _ in 0..24 {
        s.step(&c, &[0.9, 0., 0., 0., 0.]);
        unsupported += usize::from(!s.grounded);
    }
    assert_eq!(
        unsupported, 0,
        "walking uphill lost support; before={before:?}, after={:?}",
        s.position
    );
    assert!(s.position.y > before.y + 0.15);
}
