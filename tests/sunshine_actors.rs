//! Super Mario Sunshine actor tests: `TMapObjFloatOnSea` (`TLeanBlock` + `TMapObjWave`),
//! `THamuKuri` / `THaneHamuKuri` (patrol/chase/FLUDD flip/stomp), and `THamuKuriLauncher`
//! (`TLauncher` periodic spawning + FLUDD water destruction).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const IDLE: [f32; 5] = [0.0; 5];

fn sms_room() -> Value {
    json!({
        "schema_version": 1,
        "id": "sms_actors_room",
        "name": "SMS Actors Room",
        "physics_profile": "sunshine",
        "time_scale": 1.0,
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "spawn": {"position": [0.0, 0.6, 0.0], "yaw": 0.0},
        "default_variant": "main",
        "variants": [{"id": "main", "name": "Main", "goal_star": "shine_0"}],
        "fludd": {"nozzle": "hover", "water": 1.0, "start_with_spray": true},
        "meshes": [{
            "id": "floor",
            "vertices": [[-30, 0, -30], [-30, 0, 30], [30, 0, 30], [30, 0, -30]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]
        }],
        "collectibles": [{"id": "shine_0", "kind": "star", "position": [25.0, 5.0, 25.0]}],
        "enemies": []
    })
}

#[test]
fn float_on_sea_bobs_with_waves_and_tilts_under_offcenter_mario() {
    let mut doc = sms_room();
    doc["meshes"] = json!([{
        "id": "buoy_raft",
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0],
        "vertices": [[-4, 0, -4], [-4, 0, 4], [4, 0, 4], [4, 0, -4]],
        "triangles": [[0, 1, 2], [0, 2, 3]],
        "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"],
        "motion": {
            "kind": "ping_pong",
            "axis": [0.0, 1.0, 0.0],
            "speed": 0.0,
            "amplitude": 0.0,
            "float_on_sea": {
                "unit_scale": 0.01,
                "wave_amplitude": [25.0, 20.0],
                "wave_phase": [0.0, 0.0],
                "lean_rate": 0.01,
                "restore_rate": 0.01,
                "max_tilt_rad": 0.5,
                "half_width_x": 150.0,
                "half_width_z": 400.0,
                "push_dip": 40.0
            }
        }
    }]);
    doc["spawn"] = json!({"position": [1.5, 0.8, 0.0], "yaw": 0.0});
    let level: Level = serde_json::from_value(doc).unwrap();
    level.validate().unwrap();
    let c = CompiledLevel::new(level, "main").unwrap();
    let mut s = State::new(&c, 0);
    let mut max_tilt = 0.0_f64;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for _ in 0..80 {
        s.step(&c, &IDLE);
        let f = &s.json(&c)["float_on_sea"]["buoy_raft"];
        max_tilt = max_tilt.max(f["tilt_degrees"].as_f64().unwrap());
        let y = f["y_offset"].as_f64().unwrap();
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    assert!(
        max_tilt > 2.0,
        "expected TLeanBlock tilt > 2 deg, got {max_tilt}"
    );
    assert!(
        max_y - min_y > 0.1,
        "expected vertical wave/buoyancy motion, range [{min_y}, {max_y}]"
    );
}

#[test]
fn sms_hamukuri_chases_flips_on_fludd_spray_and_defeats_on_contact() {
    let mut doc = sms_room();
    doc["spawn"] = json!({"position": [0.0, 0.6, 0.0], "yaw": 0.0});
    doc["enemies"] = json!([{
        "id": "stu_0",
        "kind": "sms_hamukuri",
        "position": [0.0, 0.0, 4.0],
        "radius": 0.55,
        "health": 1,
        "sms_hamukuri": {"yaw": std::f32::consts::PI, "unit_scale": 0.01, "winged": false}
    }]);
    let level: Level = serde_json::from_value(doc).unwrap();
    level.validate().unwrap();
    let c = CompiledLevel::new(level, "main").unwrap();
    let mut s = State::new(&c, 0);

    // Step forward slightly to face +Z then spray FLUDD (action[4] = 1.0 in extended or spray button).
    let mut saw_chase = false;
    let mut saw_flipped = false;
    for i in 0..90 {
        let act = if i < 5 {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0, 0.0, 1.0]
        };
        s.step(&c, &act);
        let stu = &s.json(&c)["sms_hamukuris"][0];
        if stu["state"] == "chase" {
            saw_chase = true;
        }
        if stu["state"] == "flipped" {
            saw_flipped = true;
            break;
        }
    }
    assert!(saw_chase, "Strollin' Stu never woke into chase within 8 m");
    assert!(
        saw_flipped,
        "FLUDD spray did not flip Strollin' Stu into Jitabata"
    );

    // Walk into the flipped Strollin' Stu to defeat it without taking damage.
    let hp_before = s.health;
    let mut defeated = false;
    for _ in 0..80 {
        s.step(&c, &[0.0, 1.0, 0.0, 0.0, 0.0]);
        if s.json(&c)["sms_hamukuris"][0]["alive"] == false {
            defeated = true;
            break;
        }
    }
    assert!(
        defeated,
        "Mario did not defeat flipped Strollin' Stu on contact"
    );
    assert_eq!(
        s.health, hp_before,
        "Defeating flipped Strollin' Stu should not hurt Mario"
    );
}

#[test]
fn sms_hamukuri_launcher_spawns_periodically_and_dies_to_fludd() {
    let mut doc = sms_room();
    doc["spawn"] = json!({"position": [0.0, 0.6, -4.0], "yaw": 0.0});
    doc["enemies"] = json!([{
        "id": "launcher_0",
        "kind": "sms_hamukuri_launcher",
        "position": [0.0, 0.0, 0.0],
        "radius": 1.0,
        "health": 2,
        "sms_launcher": {
            "rotation": [0.0, 0.0, 0.0],
            "unit_scale": 0.01,
            "launch_period": 20,
            "max_active": 2
        }
    }]);
    let level: Level = serde_json::from_value(doc).unwrap();
    level.validate().unwrap();
    let c = CompiledLevel::new(level, "main").unwrap();
    let mut s = State::new(&c, 0);

    // Wait 45 frames: launcher with period 20 should spawn 2 Strollin' Stus (capped at max_active=2).
    for _ in 0..45 {
        s.step(&c, &IDLE);
    }
    let j = s.json(&c);
    assert_eq!(j["sms_launchers"]["launcher_0"]["spawned_total"], 2);
    assert_eq!(j["sms_hamukuris"].as_array().unwrap().len(), 2);

    // Now spray the launcher with FLUDD until hp reaches 0.
    for i in 0..60 {
        let act = if i < 2 {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0, 0.0, 1.0]
        };
        s.step(&c, &act);
        if s.json(&c)["sms_launchers"]["launcher_0"]["hp"] == 0 {
            break;
        }
    }
    assert_eq!(
        s.json(&c)["sms_launchers"]["launcher_0"]["hp"],
        0,
        "FLUDD spray did not destroy HamukuriLauncher"
    );
}
