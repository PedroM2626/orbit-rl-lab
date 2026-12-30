//! Compare Cloud Mario physics (`source_laws: false` vs `source_laws: true`) against
//! live 60 Hz Dolphin SB4E01 recordings (`local_assets/re/cloud_mario_dolphin_60hz.json`).
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};
use std::path::Path;

fn keys_to_action(ks: &[String]) -> [f32; 5] {
    let has = |k: &str| ks.iter().any(|x| x == k);
    let mut x = f32::from(has("d")) - f32::from(has("a"));
    let mut y = f32::from(has("s")) - f32::from(has("w"));
    if x != 0.0 && y != 0.0 {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        x *= s;
        y *= s;
    }
    [
        x,
        y,
        f32::from(has("jump")),
        f32::from(has("crouch")),
        f32::from(has("spin")),
    ]
}

fn build_arena(twisty_path: &Path, source_laws: bool) -> CompiledLevel {
    let tw: Value = serde_json::from_str(&std::fs::read_to_string(twisty_path).unwrap()).unwrap();
    let mut cloud = tw["cloud"].clone();
    cloud["source_laws"] = json!(source_laws);
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "cloud_calib_arena",
        "name": "Cloud Calib Arena",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.55, 0.0], "yaw": std::f32::consts::PI},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0], "retain_direction": true},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [150.0, 1.0, 150.0]}],
        "collectibles": [{"id": "cf", "position": [0.0, 0.55, 0.0], "kind": "cloud_flower", "radius": 0.75, "value": 1}],
        "cloud": cloud,
        "player_physics": tw["player_physics"],
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn eval_branch(c: &CompiledLevel, rows: &[Value], verbose: bool) -> Value {
    let mut s = State::new(c, 0);
    for _ in 0..70 {
        s.step(c, &[0.0; 5]);
    }
    assert!(s.cloud_form, "must be in Cloud form");
    assert_eq!(s.cloud_charges, 3, "must have 3 charges");
    let sim_y0 = s.position.y;
    let game_y0 = rows[0]["pos"][1].as_f64().unwrap() as f32 / 100.0;

    let mut sim_peak = 0.0_f32;
    let mut game_peak = 0.0_f32;
    let mut takeoff_game_y: Option<f32> = None;
    let mut takeoff_sim_y: Option<f32> = None;
    let mut errs = Vec::new();
    let mut air_errs = Vec::new();
    let mut idx = 2usize;
    while idx < rows.len() {
        let mut ks: Vec<String> = Vec::new();
        for f in [idx - 1, idx] {
            if let Some(arr) = rows[f]["keys"].as_array() {
                for v in arr {
                    if let Some(st) = v.as_str() {
                        ks.push(st.to_string());
                    }
                }
            }
        }
        let act = keys_to_action(&ks);
        let prev_sim_y = s.position.y;
        s.step(c, &act);
        let sdy = s.position.y - sim_y0;
        let gdy = rows[idx]["pos"][1].as_f64().unwrap() as f32 / 100.0 - game_y0;
        let game_grounded = rows[idx]["grounded"].as_bool().unwrap();
        if takeoff_game_y.is_none() && !game_grounded {
            let prev_g = rows[idx - 2]["pos"][1].as_f64().unwrap() as f32 / 100.0 - game_y0;
            takeoff_game_y = Some(prev_g);
            takeoff_sim_y = Some(prev_sim_y - sim_y0);
        }
        sim_peak = sim_peak.max(sdy);
        game_peak = game_peak.max(gdy);
        let err = (sdy - gdy).abs();
        errs.push(err);
        if !game_grounded {
            air_errs.push(err);
        }
        if verbose && (48..=170).contains(&idx) {
            let game_ch = rows[idx]["charges"].as_u64().unwrap();
            println!(
                "    f={idx:3} sim_dy={sdy:6.3} game_dy={gdy:6.3} err={err:5.3} sim_vy={:5.2} sim_g={} game_g={} sim_ch={} game_ch={} sim_cl={}",
                s.velocity.y, s.grounded as u8, game_grounded as u8, s.cloud_charges, game_ch, s.cloud_platforms.len()
            );
        }
        idx += 2;
    }
    let mean_err = errs.iter().sum::<f32>() / errs.len().max(1) as f32;
    let max_err = errs.iter().copied().fold(0.0_f32, f32::max);
    let air_mean = if air_errs.is_empty() {
        mean_err
    } else {
        air_errs.iter().sum::<f32>() / air_errs.len() as f32
    };
    let game_ch_end = rows.last().unwrap()["charges"].as_u64().unwrap();
    let r3 = |v: f32| (v * 1000.0).round() / 1000.0;
    let peak_from_takeoff_game = game_peak - takeoff_game_y.unwrap_or(0.0);
    let peak_from_takeoff_sim = sim_peak - takeoff_sim_y.unwrap_or(0.0);
    json!({
        "frames_60hz": rows.len(),
        "peak_game_m": r3(game_peak),
        "peak_sim_m": r3(sim_peak),
        "peak_from_takeoff_game_m": r3(peak_from_takeoff_game),
        "peak_from_takeoff_sim_m": r3(peak_from_takeoff_sim),
        "peak_from_takeoff_err_m": r3((peak_from_takeoff_sim - peak_from_takeoff_game).abs()),
        "mean_dy_err_m": r3(mean_err),
        "air_mean_dy_err_m": r3(air_mean),
        "max_dy_err_m": r3(max_err),
        "sim_charges_end": s.cloud_charges,
        "game_charges_end": game_ch_end,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let verbose_branch = args.get(1).map(String::as_str);
    let trace_path = Path::new("local_assets/re/cloud_mario_dolphin_60hz.json");
    let twisty_path = Path::new("local_assets/petari_train/twisty/twisty_retail.json");
    let data: Value = serde_json::from_str(&std::fs::read_to_string(trace_path).unwrap()).unwrap();
    let c_before = build_arena(twisty_path, false);
    let c_after = build_arena(twisty_path, true);

    let branches = [
        "single_jump_hold",
        "single_jump_tap",
        "long_jump",
        "backflip",
        "ground_spin",
        "air_spin_single",
        "air_spin_rapid",
        "air_spin_triple",
        "jump_from_cloud",
    ];
    let mut report = serde_json::Map::new();
    println!("branch             | peak(G / B / A)       | mean_dy(B -> A) | max_dy(B -> A)  | ch(G/B/A)");
    println!("-------------------+-----------------------+-----------------+-----------------+----------");
    for name in branches {
        let rows = data["branches"][name].as_array().unwrap();
        let b = eval_branch(&c_before, rows, false);
        let a = eval_branch(&c_after, rows, verbose_branch == Some(name));
        println!(
            "{name:18} | {:5.2} / {:5.2} / {:5.2} | {:6.3} -> {:6.3} | {:6.3} -> {:6.3} | {}/{}/{}",
            b["peak_game_m"].as_f64().unwrap(),
            b["peak_sim_m"].as_f64().unwrap(),
            a["peak_sim_m"].as_f64().unwrap(),
            b["mean_dy_err_m"].as_f64().unwrap(),
            a["mean_dy_err_m"].as_f64().unwrap(),
            b["max_dy_err_m"].as_f64().unwrap(),
            a["max_dy_err_m"].as_f64().unwrap(),
            b["game_charges_end"].as_u64().unwrap(),
            b["sim_charges_end"].as_u64().unwrap(),
            a["sim_charges_end"].as_u64().unwrap(),
        );
        report.insert(name.to_string(), json!({"before": b, "after": a}));
    }
    if let Some(out) = args.get(2) {
        let payload = json!({
            "date": "2026-12-25",
            "game": "SB4E01",
            "course": "Twisty Trials (Spinning and Spinning and Spinning)",
            "subject": "Super Mario Galaxy 2 Cloud Mario (CloudConfig::source_laws) paired validation against live 60 Hz Dolphin traces",
            "decompiled_functions": {
                "isPlayerModeCloud__11MarioModuleCFv": "0x803ee860 (mPlayerMode == 12)",
                "Mario::getJumpPower (fn_803B1BA0)": "0x803b1ba0 (jump_type 0 = 24.0 u/frame = 14.4 m/s; other jumps unchanged)",
                "Mario::getJumpGravity (fn_8039A810)": "0x8039a810 (descent gravity * 0.5 via r2+0xcec = 0x807df98c)",
                "MarioActor::updateSwingAction": "0x803c2d10 (keeps 79-frame spin wait in air and clears air-spin-used bit while charges > 0)",
                "SpinCloudBlockGroup::__ct": "0x8030acc0 (pool of 16 SpinCloudBlock actors)",
                "SpinCloudBlockGroup::movement": "0x8030ae10 (20-frame spawn cooldown; spawns on both ground and air spins at MR::getPlayerPos)",
                "SpinCloudBlock::__ct": "0x80309a70 (SpringValue k=0.03, damp=0.93, limit=60 cm)",
                "SpinCloudBlock::receiveOtherMsg": "0x80309fd0 (+8.0 cm/frame spring impulse with 10-frame touch cooldown; non-Cloud/non-Bee touch destroys cloud)",
                "SpinCloudBlock::exeTransform (fn_8030A130)": "0x8030a130 (30 frames; +10 cm/frame rise up to 160 cm; 10 cm/frame horizontal tracking while airborne)",
                "SpinCloudBlock::exeWait (fn_8030A380)": "0x8030a380 (301 frames at scale 1.0)",
                "SpinCloudBlock::exeDisperse (fn_8030A790)": "0x8030a790 (61 frames cosine ease-in scale 1.0 -> 0.1)"
            },
            "note": "In Dolphin SB4E01.s01 the starting island at (1261, -1136, -9802) drifts down at -0.66 cm/frame, while the simulator arena uses a static flat floor; peak_from_takeoff_* removes that pre-takeoff drift for pure flight jumps, while cloud-spin branches are independent of the island once Mario rides his spawned clouds.",
            "branches": report,
        });
        std::fs::write(out, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
    }
}
