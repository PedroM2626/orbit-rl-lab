//! Lethal Lava Land's volcano: the lava boost and the actors of acts 5 and 6,
//! with the source's figures.
use glam::{Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const IDLE: [f32; 5] = [0.0; 5];

fn volcano(spawn: [f32; 3]) -> CompiledLevel {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/levels/sm64_lll_volcano_original.json"
    );
    let mut level: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    level["spawn"] = json!({"position": spawn, "yaw": 0});
    CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "static").unwrap()
}
fn pose(state: &State, c: &CompiledLevel, mesh: &str) -> (Vec3, Quat) {
    let found = state.json(c)["mesh_poses"][mesh].clone();
    let list = |key: &str| -> Vec<f32> { serde_json::from_value(found[key].clone()).unwrap() };
    (
        Vec3::from_slice(&list("position")),
        Quat::from_slice(&list("rotation")),
    )
}

#[test]
fn lava_throws_mario_up_burning_three_wedges_until_the_third_burn() {
    // The middle of the lake at the bottom of the volcano.
    let c = volcano([0.0, 0.46, 0.0]);
    let mut s = State::new(&c, 0);
    let floor = 0.45;
    let (mut peaks, mut burns) = (vec![0.0_f32], vec![]);
    let mut health = s.health;
    for control in 0..400 {
        s.step(&c, &IDLE);
        if s.health != health {
            health = s.health;
            burns.push(control);
            peaks.push(0.0);
        }
        let peak = peaks.last_mut().unwrap();
        *peak = peak.max(s.position.y - floor);
        if s.terminated {
            break;
        }
    }
    assert_eq!(burns.len(), 3, "{burns:?}");
    assert!(s.terminated && s.health == 0);
    // 84 units a frame losing 3.2: 27 frames and 11.45 m up.
    for peak in &peaks[1..3] {
        assert!((peak - 11.45).abs() < 0.1, "{peaks:?}");
    }
    // The flight takes the same controls each time.
    assert_eq!(burns[1] - burns[0], burns[2] - burns[1], "{burns:?}");
}

#[test]
fn a_checkerboard_platform_waits_then_runs_its_track_turning_across_it() {
    let c = volcano([-7.64, 1.1, 16.64]);
    let mut s = State::new(&c, 0);
    let mesh = "lll_platformontrack_107";
    let (home, rest) = pose(&s, &c, mesh);
    let mut moved = None;
    for control in 0..60 {
        s.step(&c, &IDLE);
        if moved.is_none() && pose(&s, &c, mesh).0.distance(home) > 1e-4 {
            moved = Some(control);
        }
    }
    // 21 frames of standing, after the controls he takes to land.
    let moved = moved.expect("the platform never left");
    assert!((21..32).contains(&moved), "{moved}");
    let before = pose(&s, &c, mesh).0;
    s.step(&c, &IDLE);
    let (after, facing) = pose(&s, &c, mesh);
    assert!(
        (after.distance(before) - 0.1).abs() < 1e-3,
        "{after} {before}"
    );
    assert!(s.grounded);
    // It turns from its resting yaw toward a quarter turn past the track's.
    assert!(facing.angle_between(rest) > 0.1, "{facing}");
    let ahead = (after - before).normalize();
    let long_side = facing * Vec3::X;
    assert!(long_side.dot(ahead) < -0.7, "{long_side} {ahead}");
}

#[test]
fn the_falling_wall_comes_down_into_a_bridge_and_rises_again() {
    let c = volcano([0.0, 12.5, 26.0]);
    let mut s = State::new(&c, 0);
    let mesh = "lll_lllvolcanofallingtrap_105";
    // The pitch of the wall, from upright toward flat across the gap.
    let tilt = |s: &State| -(pose(s, &c, mesh).1 * Vec3::Y).z;
    let mut tilts = vec![];
    for _ in 0..240 {
        s.step(&c, &IDLE);
        tilts.push(tilt(&s).clamp(-1.0, 1.0).asin().to_degrees());
    }
    let flat = tilts.iter().position(|&t| t > 89.95).expect("never flat");
    // The pitch speed gains 4 units a frame each frame: a quarter turn takes 29 frames.
    assert_eq!(flat, 29, "{tilts:?}");
    // 50 frames flat, then 144 units a frame back up.
    assert!(tilts[flat + 49] > 89.0, "{}", tilts[flat + 49]);
    let rise = tilts[flat + 70] - tilts[flat + 80];
    assert!(
        (rise - 10.0 * 144.0 * 360.0 / 65536.0).abs() < 0.05,
        "{rise}"
    );
    // Upright until 200 frames after it started to rise, then it falls again.
    assert!(tilts[flat + 180] < 0.01, "{}", tilts[flat + 180]);
}

#[test]
fn the_fire_bar_block_wakes_near_mario_and_carries_him_round() {
    let c = volcano([4.17, 24.1, 6.5]);
    let mut s = State::new(&c, 0);
    let mesh = "lll_lllrotatingblockwithfirebars_106";
    for _ in 0..30 {
        s.step(&c, &IDLE);
    }
    assert!(s.grounded);
    let (_, before) = pose(&s, &c, mesh);
    let arm = s.position - Vec3::new(4.17, s.position.y, 5.83);
    for _ in 0..32 {
        s.step(&c, &IDLE);
    }
    let (_, after) = pose(&s, &c, mesh);
    // -256 angle units a frame is a sixteenth of a turn in 16 frames.
    let turned = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_4);
    assert!(
        after.angle_between(turned * before) < 0.01,
        "{before} {after}"
    );
    let carried = s.position - Vec3::new(4.17, s.position.y, 5.83);
    assert!(carried.distance(turned * arm) < 0.05, "{arm} {carried}");
    assert_eq!(s.health, 8);
}
