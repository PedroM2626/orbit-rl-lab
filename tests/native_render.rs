//! Batched native camera images (`Batch::render`).
use mario_rl::{
    level::Level,
    sim::{Batch, Camera},
};
use serde_json::json;

fn level() -> Level {
    serde_json::from_value(json!({
        "schema_version": 1, "id": "render", "name": "Render",
        "spawn": {"position": [0, 0.5, 0], "yaw": 0.0}, "bounds": {"min": [-60, -20, -60], "max": [60, 40, 60]},
        "meshes": [{"id": "floor", "vertices": [[-40, 0, -40], [40, 0, -40], [40, 0, 40], [-40, 0, 40]],
            "triangles": [[0, 2, 1], [0, 3, 2]]}],
        "collectibles": [{"id": "coin", "kind": "coin", "position": [0, 1.0, 3.0], "radius": 0.4, "value": 1}]
    }))
    .unwrap()
}

fn reddish(p: &[u8]) -> bool {
    p[0] as i32 > p[1] as i32 + 60 && p[0] as i32 > p[2] as i32 + 60
}

fn yellowish(p: &[u8]) -> bool {
    p[0] > 140 && p[1] > 120 && (p[2] as i32) < p[1] as i32 - 60
}

fn camera(channels: usize) -> Camera {
    Camera {
        width: 48,
        height: 48,
        fov: 75.0,
        distance: 5.0,
        lift: 2.2,
        far: 60.0,
        channels,
        pose: None,
    }
}

#[test]
fn every_environment_gets_an_image_with_sky_floor_and_objects() {
    let batch = Batch::new(level(), "", 6, 0).unwrap();
    let mut rgb = vec![0u8; 6 * 48 * 48 * 3];
    batch.render(&camera(3), &mut rgb).unwrap();
    let frame = 48 * 48 * 3;
    for image in rgb.chunks(frame) {
        // sky at the top row, floor at the bottom row
        assert_eq!(&image[0..3], &[107, 153, 219]);
        let bottom = &image[frame - 3..];
        assert!(bottom[1] > bottom[2], "floor is green: {bottom:?}");
        assert_eq!(
            image,
            &rgb[..frame],
            "identical states give identical images"
        );
    }
    // the red character and the yellow coin are both visible
    let mut big = camera(3);
    big.width = 96;
    big.height = 96;
    let mut large = vec![0u8; 6 * 96 * 96 * 3];
    batch.render(&big, &mut large).unwrap();
    let first = &large[..96 * 96 * 3];
    let red = first.chunks(3).filter(|p| reddish(p)).count();
    let yellow = first.chunks(3).filter(|p| yellowish(p)).count();
    assert!(red > 4 && yellow > 2, "red {red}, yellow {yellow}");
}

#[test]
fn grayscale_is_the_luminance_of_the_color_image() {
    let batch = Batch::new(level(), "", 1, 0).unwrap();
    let mut rgb = vec![0u8; 48 * 48 * 3];
    let mut gray = vec![0u8; 48 * 48];
    batch.render(&camera(3), &mut rgb).unwrap();
    batch.render(&camera(1), &mut gray).unwrap();
    for (g, p) in gray.iter().zip(rgb.chunks(3)) {
        let expected = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        assert!((*g as f32 - expected).abs() <= 1.0);
    }
}

#[test]
fn the_image_follows_the_state_and_collected_items_disappear() {
    let mut batch = Batch::new(level(), "", 1, 0).unwrap();
    let mut before = vec![0u8; 48 * 48 * 3];
    batch.render(&camera(3), &mut before).unwrap();
    let mut obs = vec![0f32; mario_rl::sim::OBS_DIM];
    let (mut r, mut t, mut tr) = ([0f32], [0u8], [0u8]);
    for _ in 0..40 {
        batch.step(
            &[0.0, 1.0, 0.0, 0.0, 0.0],
            &mut obs,
            &mut r,
            &mut t,
            &mut tr,
        );
    }
    assert_eq!(batch.states[0].coins, 1, "walked through the coin");
    let mut after = vec![0u8; 48 * 48 * 3];
    batch.render(&camera(3), &mut after).unwrap();
    assert_ne!(before, after);
    let yellow = after.chunks(3).filter(|p| yellowish(p)).count();
    assert_eq!(yellow, 0, "the collected coin is not drawn");
}

#[test]
fn invalid_cameras_and_buffers_are_rejected() {
    let batch = Batch::new(level(), "", 2, 0).unwrap();
    let mut small = vec![0u8; 10];
    assert!(batch.render(&camera(3), &mut small).is_err());
    let mut buffer = vec![0u8; 2 * 48 * 48 * 2];
    assert!(batch.render(&camera(2), &mut buffer).is_err());
    let mut wide = camera(1);
    wide.fov = 200.0;
    let mut buffer = vec![0u8; 2 * 48 * 48];
    assert!(batch.render(&wide, &mut buffer).is_err());
}
