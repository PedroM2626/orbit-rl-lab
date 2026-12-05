//! Lethal Lava Land's volcano: the lava boost and the actors of acts 5 and 6,
//! with the source's figures.
use glam::{Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const IDLE: [f32; 5] = [0.0; 5];

fn volcano_opt(spawn: [f32; 3]) -> Option<CompiledLevel> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/levels/sm64_lll_volcano_original.json"
    );
    let raw = std::fs::read(path).ok()?;
    let mut level: Value = serde_json::from_slice(&raw).unwrap();
    level["spawn"] = json!({"position": spawn, "yaw": 0});
    Some(CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "static").unwrap())
}

fn n64_test_level_base() -> Value {
    json!({
        "schema_version": 1,
        "id": "n64_test_room",
        "name": "N64 Test Room",
        "physics_profile": "mario64",
        "time_scale": 1.0,
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "spawn": {"position": [0.0, 0.55, 0.0], "yaw": 0.0},
        "default_variant": "static",
        "variants": [{"id": "static", "name": "Static", "goal_star": "star_0"}],
        "meshes": [],
        "hazards": [],
        "enemies": [],
        "collectibles": [{"id": "star_0", "kind": "star", "position": [50.0, 50.0, 50.0]}],
        "player_physics": {
            "run_speed": 9.6,
            "jump_speeds": [12.6, 15.6, 20.7],
            "jump_run_factors": [0.25, 0.25, 0.0],
            "jump_horizontal_factor": 0.8,
            "triple_min_speed": 6.0,
            "combo_min_speed": 0.0,
            "combo_seconds": 0.16666667,
            "combo_from_landing": true,
            "terminal_speed": 22.5,
            "ground_response": {
                "start_speed": 2.4,
                "drive": 9.9,
                "drag": 0.7,
                "coast_deceleration": 9.0,
                "brake_deceleration": 36.0,
                "brake_threshold": 4.8,
                "turn_speed": 6.0
            },
            "jump_response": {
                "drive": 13.5,
                "coast_deceleration": 3.15,
                "limit_deceleration": 9.0,
                "forward_threshold": 9.6,
                "reverse_threshold": 4.8,
                "lateral_speed": 3.0,
                "reverse_limit_deceleration": 18.0
            },
            "n64_turnaround_motion": true,
            "n64_touchdown_stop": true,
            "n64_landing_recovery": true,
            "n64_walking": true,
            "n64_lava_boost": true
        }
    })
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
    let Some(c) = volcano_opt([0.0, 0.46, 0.0]) else {
        return;
    };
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
    let Some(c) = volcano_opt([-7.64, 1.1, 16.64]) else {
        return;
    };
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
    let Some(c) = volcano_opt([0.0, 12.5, 26.0]) else {
        return;
    };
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
    let Some(c) = volcano_opt([4.17, 24.1, 6.5]) else {
        return;
    };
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

#[test]
fn small_bully_chases_knocks_back_and_dies_in_lava() {
    let mut doc = n64_test_level_base();
    doc["meshes"] = serde_json::json!([
        {
            "id": "island",
            "vertices": [[-4, 0, -4], [-4, 0, 4], [4, 0, 4], [4, 0, -4]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]
        },
        {
            "id": "lava",
            "vertices": [[-20, -2, -20], [-20, -2, 20], [20, -2, 20], [20, -2, -20]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "surfaces": ["SURFACE_BURNING", "SURFACE_BURNING"]
        }
    ]);
    doc["hazards"] = serde_json::json!([]);
    doc["spawn"] = serde_json::json!({"position": [0.0, 0.55, -2.5], "yaw": 0.0});
    doc["enemies"] = serde_json::json!([{
        "id": "bully_0",
        "kind": "sm64_bully",
        "position": [0.0, 0.0, 1.5],
        "radius": 0.73,
        "sm64_bully": {"yaw": 0.0, "unit_scale": 0.01}
    }]);
    let level: Level = serde_json::from_value(doc).unwrap();
    level.validate().unwrap();
    let c = CompiledLevel::new(level, "static").unwrap();
    let mut s = State::new(&c, 0);
    // Walk toward the bully until contact pushes it into knockback and toward the lava.
    let mut knocked = false;
    let mut died = false;
    let mut saw_coin = false;
    let mut collected_coin = false;
    for _ in 0..260 {
        let action = if died {
            IDLE
        } else {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        };
        s.step(&c, &action);
        let j = s.json(&c);
        let b = &j["sm64_bullies"]["bully_0"];
        if b["action"] == "knockback" {
            knocked = true;
        }
        if b["alive"] == false {
            died = true;
        }
        if j["sm64_coins"].as_array().is_some_and(|a| !a.is_empty()) {
            saw_coin = true;
        }
        if s.coins > 0 {
            collected_coin = true;
            break;
        }
    }
    assert!(knocked, "bully never entered knockback on Mario contact");
    assert!(died, "knocked-back bully did not die upon reaching lava");
    assert!(
        saw_coin || collected_coin,
        "bully lava death did not spawn a MovingYellowCoin (`bully_spawn_coin`)"
    );
    assert_eq!(
        s.health, 8,
        "INTERACT_BULLY pushes Mario without losing health"
    );
}

#[test]
fn bouncing_fireball_spawns_bounces_and_damages_mario() {
    let mut doc = n64_test_level_base();
    doc["meshes"] = serde_json::json!([
        {
            "id": "floor",
            "vertices": [[-20, 0, -20], [-20, 0, 20], [20, 0, 20], [20, 0, -20]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]
        }
    ]);
    doc["hazards"] = serde_json::json!([]);
    doc["spawn"] = serde_json::json!({"position": [0.0, 0.55, 6.0], "yaw": 0.0});
    doc["enemies"] = serde_json::json!([{
        "id": "fireball_0",
        "kind": "sm64_bouncing_fireball",
        "position": [0.0, 0.0, 0.0],
        "radius": 0.5,
        "sm64_bouncing_fireball": {"yaw": 0.0, "unit_scale": 0.01}
    }]);
    let level: Level = serde_json::from_value(doc).unwrap();
    level.validate().unwrap();
    let c = CompiledLevel::new(level, "static").unwrap();
    let mut s = State::new(&c, 0);
    let mut saw_action1 = false;
    let mut max_z = 0.0_f64;
    for _ in 0..80 {
        s.step(&c, &IDLE);
        let j = s.json(&c);
        if let Some(arr) = j["sm64_fireballs"].as_array() {
            for f in arr {
                if f["action"].as_u64() == Some(1) {
                    saw_action1 = true;
                }
                if let Some(z) = f["position"][2].as_f64() {
                    max_z = max_z.max(z);
                }
            }
        }
    }
    assert!(saw_action1, "fireball never bounced into forward launch");
    assert!(
        max_z > 5.0,
        "fireball did not travel forward: max_z={max_z}"
    );
    assert!(
        s.health < 8,
        "bouncing fireball did not damage standing Mario"
    );
}

#[test]
fn n64_hurt_counter_drains_over_twelve_controls_matching_libsm64() {
    let mut doc = n64_test_level_base();
    doc["meshes"] = json!([{
        "id": "lava",
        "vertices": [[-20, 0, -20], [-20, 0, 20], [20, 0, 20], [20, 0, -20]],
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "surfaces": ["SURFACE_BURNING", "SURFACE_BURNING"]
    }]);
    doc["player_physics"]["n64_hurt_counter"] = json!(true);
    doc["spawn"] = json!({"position": [0.0, 0.46, 0.0], "yaw": 0});
    let level: Level = serde_json::from_value(doc).unwrap();
    let c = CompiledLevel::new(level, "static").unwrap();
    let mut s = State::new(&c, 0);
    let mut raws = Vec::new();
    for _ in 0..16 {
        s.step(&c, &IDLE);
        let j = s.json(&c);
        raws.push((s.health, j["n64_health_raw"].as_i64().unwrap()));
    }
    let start = raws
        .iter()
        .position(|&(_, r)| r < 0x880)
        .expect("never drained");
    assert_eq!(raws[start].1, 0x840, "{raws:?}");
    assert_eq!(raws[start + 11].1, 0x580, "{raws:?}");
    assert_eq!(raws[start + 11].0, 5, "{raws:?}");
    assert_eq!(raws[start + 12].1, 0x580, "{raws:?}");
}

#[test]
fn n64_flame_burn_hops_runs_drains_and_recovers() {
    let mut doc = n64_test_level_base();
    doc["player_physics"]["n64_flame_burn"] = json!(true);
    doc["meshes"] = json!([{
        "id": "floor",
        "vertices": [[-40, 0, -40], [-40, 0, 40], [40, 0, 40], [40, 0, -40]],
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]
    }]);
    doc["hazards"] = json!([]);
    doc["spawn"] = json!({"position": [0.0, 0.55, 6.0], "yaw": 0.0});
    doc["enemies"] = json!([{
        "id": "fireball_0",
        "kind": "sm64_bouncing_fireball",
        "position": [0.0, 0.0, 0.0],
        "radius": 0.5,
        "sm64_bouncing_fireball": {"yaw": 0.0, "unit_scale": 0.01}
    }]);
    let level: Level = serde_json::from_value(doc).unwrap();
    let c = CompiledLevel::new(level, "static").unwrap();
    let mut s = State::new(&c, 0);
    let mut hit_step = None;
    let mut peak_y = 0.0_f32;
    for step in 0..160 {
        s.step(&c, &IDLE);
        let raw = s.json(&c)["n64_health_raw"].as_i64().unwrap();
        if hit_step.is_none() && raw < 0x880 {
            hit_step = Some(step);
        }
        if hit_step.is_some() {
            peak_y = peak_y.max(s.position.y);
        }
    }
    assert!(hit_step.is_some(), "flame never ignited Mario");
    assert!(
        peak_y > 1.5,
        "ACT_BURNING_JUMP did not hop: peak_y={peak_y}"
    );
    assert!(
        s.position.z > 10.0,
        "ACT_BURNING_GROUND did not run forward: z={}",
        s.position.z
    );
    assert!(
        s.health < 8 && s.health > 0,
        "expected partial burn health loss, got {}",
        s.health
    );
}

#[test]
fn n64_slope_sliding_slides_on_very_slippery_15_deg_ramp_and_stands_on_default() {
    let slope_tan = (15.0_f32).to_radians().tan();
    let make = |surface: &str| {
        let mut doc = n64_test_level_base();
        doc["player_physics"]["n64_slope_sliding"] = json!(true);
        doc["hazards"] = json!([]);
        doc["meshes"] = json!([{
            "id": "ramp",
            "vertices": [
                [-20.0, 40.0 * slope_tan, -40.0],
                [-20.0, -40.0 * slope_tan, 40.0],
                [20.0, -40.0 * slope_tan, 40.0],
                [20.0, 40.0 * slope_tan, -40.0]
            ],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "surfaces": [surface, surface]
        }]);
        doc["spawn"] = json!({"position": [0.0, 0.55, 0.0], "yaw": 0.0});
        let level: Level = serde_json::from_value(doc).unwrap();
        CompiledLevel::new(level, "static").unwrap()
    };
    let c_slip = make("SURFACE_VERY_SLIPPERY");
    let mut s_slip = State::new(&c_slip, 0);
    for _ in 0..40 {
        s_slip.step(&c_slip, &IDLE);
    }
    assert!(
        s_slip.position.z > 4.0,
        "expected slide on 15 deg very slippery ramp, z={}",
        s_slip.position.z
    );

    let c_def = make("SURFACE_DEFAULT");
    let mut s_def = State::new(&c_def, 0);
    for _ in 0..40 {
        s_def.step(&c_def, &IDLE);
    }
    assert!(
        s_def.position.z.abs() < 0.2,
        "expected no slide on 15 deg default ramp, z={}",
        s_def.position.z
    );
}
