use mario_rl::{
    level::Level,
    sim::{Batch, OBS_DIM},
};
use serde_json::{json, Value};

fn document() -> Value {
    json!({"schema_version":1,"id":"ranges","name":"Range sensors",
      "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-50,-50],"max":[50,50,50]},
      "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[80,1,80]},
        {"id":"moving","position":[0,4,0],"size":[2,1,2],"motion":{"kind":"ping_pong","axis":[1,0,0],"amplitude":2,"speed":1}},
        {"id":"sphere","shape":"sphere","position":[6,1,0],"radius":1}]})
}
fn batch(v: Value) -> Batch {
    Batch::new(serde_json::from_value::<Level>(v).unwrap(), "", 1, 7).unwrap()
}
fn step(b: &mut Batch, a: &[f32], frames: usize) {
    let mut obs = vec![0.; OBS_DIM];
    let mut reward = [0.];
    let mut term = [0];
    let mut trunc = [0];
    for _ in 0..frames {
        b.step(a, &mut obs, &mut reward, &mut term, &mut trunc);
    }
}
#[test]
fn normalized_rays_hit_boxes_spheres_inside_volumes_and_miss_without_changing_state() {
    let b = batch(document());
    let before = b.states[0].json(&b.compiled);
    let rays = [
        0., 2., 0., 0., -17., 0., 0., 2., 0., 0., 1., 0., 0., -0.5, 0., 1., 0., 0., 3., 1., 0.,
        10., 0., 0., 100., 2., 0., 0., -1., 0.,
    ];
    let mut output = [0.; 5];
    b.ray_distances(&rays, 5, 20., &mut output).unwrap();
    assert_eq!(output, [2., 1.5, 0., 2., 20.]);
    assert_eq!(before, b.states[0].json(&b.compiled));
    let mut unchanged = [77.; 5];
    let mut invalid = rays;
    invalid[0] = f32::NAN;
    assert!(b.ray_distances(&invalid, 5, 20., &mut unchanged).is_err());
    assert_eq!(unchanged, [77.; 5]);
    assert!(b.ray_distances(&rays, 5, -1., &mut unchanged).is_err());
}
#[test]
fn distances_follow_current_platform_pose_and_collapsing_meshes() {
    let mut b = batch(document());
    step(&mut b, &[0.; 5], 60);
    let (position, _) = b.compiled.level.platforms[1].pose(b.states[0].time);
    let mut out = [0.];
    b.ray_distances(&[0., 4., 0., 1., 0., 0.], 1, 20., &mut out)
        .unwrap();
    assert!((out[0] - (position.x - 1.)).abs() < 1e-5);
    let mut v = document();
    v["spawn"]["position"] = json!([0, 2.45, 0]);
    v["meshes"] = json!([{"id":"collapse","vertices":[[-2,2,-2],[2,2,-2],[2,2,2],[-2,2,2]],
        "triangles":[[0,2,1],[0,3,2]],"collapse":{"seconds":0.05}}]);
    // Put the origin under the unrelated moving platform.
    let mut b = batch(v);
    let ray = [0., 3., 0., 0., -1., 0.];
    b.ray_distances(&ray, 1, 20., &mut out).unwrap();
    assert!((out[0] - 1.).abs() < 1e-6);
    step(&mut b, &[0.; 5], 10);
    b.ray_distances(&ray, 1, 20., &mut out).unwrap();
    assert!((out[0] - 3.).abs() < 1e-6);
}
#[test]
fn scaled_cloud_collision_is_visible_to_sensors_outside_its_original_bounds() {
    let mut v = document();
    v["physics_profile"] = json!("sunshine");
    v["fludd"] = json!({"nozzle":"hover","water_max":100,"start_with_spray":true});
    v["meshes"] = json!([{"id":"cloud","position":[0,0.3,4],"vertices":[[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]],
        "triangles":[[0,2,1],[0,3,2]],"motion":{"kind":"ping_pong","axis":[0,1,0],"speed":0,
            "ride_cloud":{"unit_scale":0.01,"water_radius":1}}}]);
    let mut b = batch(v);
    let mut out = [0.];
    let ray = [2.1, 2., 4., 0., -1., 0.];
    b.ray_distances(&ray, 1, 20., &mut out).unwrap();
    assert!((out[0] - 2.).abs() < 1e-6);
    step(&mut b, &[0., 0., 0., 0., 1.], 280);
    b.ray_distances(&ray, 1, 20., &mut out).unwrap();
    assert!((out[0] - 1.7).abs() < 1e-5);
}
#[test]
fn c_abi_rejects_invalid_counts_before_reading_buffers() {
    let b = batch(document());
    let mut out = [77.];
    let ray = [0., 2., 0., 0., -1., 0.];
    unsafe {
        assert_eq!(
            mario_rl::mrl_raycast(&b, ray.as_ptr(), 1, 20., out.as_mut_ptr()),
            0
        );
        assert_eq!(out, [2.]);
        assert_eq!(
            mario_rl::mrl_raycast(&b, std::ptr::null(), usize::MAX, 20., out.as_mut_ptr()),
            -1
        );
        assert_eq!(out, [2.]);
    }
}

#[test]
fn long_range_preserves_a_close_thin_triangle_hit() {
    let mut v = document();
    v["platforms"] = json!([]);
    v["meshes"] = json!([{"id":"thin","vertices":[[-2,0.0001,-2],[2,0.0001,-2],[2,0.0001,2],[-2,0.0001,2]],"triangles":[[0,2,1],[0,3,2]]}]);
    let b = batch(v);
    let mut out = [0.];
    b.ray_distances(&[0., 0., 0., 0., 1., 0.], 1, 10000., &mut out)
        .unwrap();
    assert!((out[0] - 0.0001).abs() < 1e-8, "{out:?}");
}
