use glam::{Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State},
};
use serde_json::{json, Value};
use std::f32::consts::FRAC_PI_2;

fn fixture(shrink: f32, x: f32, rotated: bool) -> Level {
    let (position, q) = if rotated {
        (Vec3::new(3., 2., -1.), Quat::from_rotation_z(FRAC_PI_2))
    } else {
        (Vec3::ZERO, Quat::IDENTITY)
    };
    let spawn = position + q * Vec3::new(x, 0.45, 0.);
    let gravity = q * Vec3::new(0., -28., 0.);
    serde_json::from_value(json!({
        "schema_version":1,"id":"shrinking","name":"Shrinking collision",
        "spawn":{"position":spawn},"gravity":{"mode":"uniform","vector":gravity},
        "bounds":{"min":[-100,-100,-100],"max":[100,100,100]},
        "meshes":[{"id":"tile","position":position,"rotation":[0,0,if rotated {FRAC_PI_2} else {0.}],
            "vertices":[[-5,0,-5],[5,0,5],[5,0,-5],[-5,0,5]],"triangles":[[0,1,2],[0,3,1]],
            "collapse":{"seconds":2,"shrink_to":shrink}}]
    })).unwrap()
}

fn scale(state: &State, c: &CompiledLevel) -> Vec3 {
    serde_json::from_value(state.json(c)["mesh_poses"]["tile"]["scale"].clone()).unwrap()
}

#[test]
fn local_xz_shrink_preserves_height_and_snapshot_clone_and_reset() {
    for rotated in [false, true] {
        let c = CompiledLevel::new(fixture(0.3, 0., rotated), "").unwrap();
        let mut s = State::new(&c, 0);
        assert_eq!(scale(&s, &c), Vec3::ONE);
        for _ in 0..30 {
            s.step(&c, &[0.; 5]);
        }
        let size = scale(&s, &c);
        assert!((size.x - 0.65).abs() < 0.01);
        assert_eq!(size.y, 1.);
        assert_eq!(size.x, size.z);
        let expected = if rotated {
            Vec3::new(2.55, 2., -1.)
        } else {
            Vec3::new(0., 0.45, 0.)
        };
        assert!(
            s.position.distance(expected) < 0.01,
            "rotated={rotated}, p={:?}",
            s.position
        );
        assert_eq!(scale(&s.clone(), &c), size);
        assert_eq!(scale(&State::new(&c, 1), &c), Vec3::ONE);
    }
}

#[test]
fn an_edge_loses_support_before_disappearance_while_the_centre_remains_solid() {
    let edge_c = CompiledLevel::new(fixture(0.3, 4., false), "").unwrap();
    let centre_c = CompiledLevel::new(fixture(0.3, 0., false), "").unwrap();
    let mut edge = State::new(&edge_c, 0);
    let mut centre = State::new(&centre_c, 0);
    for _ in 0..45 {
        edge.step(&edge_c, &[0.; 5]);
        centre.step(&centre_c, &[0.; 5]);
    }
    assert!(!edge.grounded && edge.position.y < 0.);
    assert!((centre.position.y - 0.45).abs() < 0.01);
    assert_eq!(edge.json(&edge_c)["collapsed_meshes"], json!([]));
    for _ in 0..30 {
        centre.step(&centre_c, &[0.; 5]);
    }
    assert_eq!(centre.json(&centre_c)["collapsed_meshes"], json!(["tile"]));
}

#[test]
fn dpd_stop_arms_and_freezes_collapse_countdown_until_released() {
    let c = CompiledLevel::new(fixture(0.3, 0., false), "").unwrap();
    let mut s = State::new(&c, 0);
    s.set_collapse_paused(0, true);
    assert!(s.collapse_paused(0));
    // Stand on the tile for 30 ticks (1.0 s) while paused: timer must not advance or shrink.
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(scale(&s, &c), Vec3::ONE);
    assert_eq!(s.json(&c)["collapsed_meshes"], json!([]));

    // Release star-pointer pause: countdown resumes and collapses after 60 ticks (2.0 s).
    s.set_collapse_paused(0, false);
    assert!(!s.collapse_paused(0));
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    let mid = scale(&s, &c);
    assert!(mid.x < 0.7 && mid.x > 0.6, "mid scale={mid:?}");
    for _ in 0..35 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.json(&c)["collapsed_meshes"], json!(["tile"]));
}

#[test]
fn rays_follow_the_shrunken_geometry_in_rotated_local_axes() {
    for rotated in [false, true] {
        let mut batch = Batch::new(fixture(0.3, 0., rotated), "", 1, 0).unwrap();
        let (p, q) = if rotated {
            (Vec3::new(3., 2., -1.), Quat::from_rotation_z(FRAC_PI_2))
        } else {
            (Vec3::ZERO, Quat::IDENTITY)
        };
        let direction = q * Vec3::NEG_Y;
        let mut rays = Vec::new();
        for x in [0., 4.] {
            rays.extend_from_slice(&(p + q * Vec3::new(x, 2., 0.)).to_array());
            rays.extend_from_slice(&direction.to_array());
        }
        let mut distances = [0.; 2];
        batch.ray_distances(&rays, 2, 10., &mut distances).unwrap();
        assert!((distances[1] - 2.).abs() < 0.001);
        for _ in 0..30 {
            batch.states[0].step(&batch.compiled, &[0.; 5]);
        }
        let before = batch.states[0].json(&batch.compiled);
        batch.ray_distances(&rays, 2, 10., &mut distances).unwrap();
        assert!((distances[0] - 2.).abs() < 0.001);
        assert_eq!(distances[1], 10.);
        assert_eq!(batch.states[0].json(&batch.compiled), before);
    }
}

#[test]
fn invalid_shrink_scales_are_rejected_and_legacy_collapse_stays_full_size() {
    for value in [-1., 0., 1.01] {
        let mut d = serde_json::to_value(fixture(1., 0., false)).unwrap();
        d["meshes"][0]["collapse"]["shrink_to"] = json!(value);
        assert!(serde_json::from_value::<Level>(d)
            .unwrap()
            .validate()
            .is_err());
    }
    let mut d = serde_json::to_value(fixture(1., 4., false)).unwrap();
    d["meshes"][0]["collapse"]
        .as_object_mut()
        .unwrap()
        .remove("shrink_to");
    let c = CompiledLevel::new(serde_json::from_value(d).unwrap(), "").unwrap();
    let mut s = State::new(&c, 0);
    for _ in 0..45 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded);
    assert_eq!(s.json(&c)["mesh_poses"]["tile"], Value::Null);
}
