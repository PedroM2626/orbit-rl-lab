use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn data(spec: Value) -> Value {
    let mut lava = json!({"path":[[0,2,0],[2,2,0]],"unit_scale":0.01,"wait_frames":0});
    for (k, v) in spec.as_object().unwrap() {
        lava[k] = v.clone();
    }
    json!({"schema_version":1,"id":"prominence","name":"Prominence",
        "physics_profile":"galaxy", "spawn":{"position":[0,0.45,10]},
        "bounds":{"min":[-100,-100,-100],"max":[100,100,100]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[100,1,100]}],
        "hazards":[{"id":"lava","kind":"lava_prominence","position":[-5,2,0],"lava_prominence":lava}]})
}
fn compile(value: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value(value).unwrap(), "").unwrap()
}
fn lava(s: &State, c: &CompiledLevel) -> Value {
    s.json(c)["lava_prominences"]["lava"].clone()
}
fn advance(s: &mut State, c: &CompiledLevel, count: usize) {
    for _ in 0..count {
        s.step(c, &[0.; 5]);
        assert!(!s.done());
    }
}

#[test]
fn source_frame_boundaries_include_the_extra_entry_tick_and_restart() {
    let c = compile(data(json!({})));
    let mut s = State::new(&c, 0);
    assert_eq!(lava(&s, &c)["position"], json!([-5., 2., 0.]));
    advance(&mut s, &c, 46);
    assert_eq!(lava(&s, &c)["phase"], "enter");
    assert_eq!(lava(&s, &c)["visible"], false);
    advance(&mut s, &c, 1);
    let x = lava(&s, &c)["position"][0].as_f64().unwrap();
    assert!((x + 2.6).abs() < 1e-5);
    advance(&mut s, &c, 7);
    assert_eq!(lava(&s, &c)["phase"], "rail");
    assert!((lava(&s, &c)["position"][0].as_f64().unwrap() - 0.2).abs() < 1e-5);
    advance(&mut s, &c, 5);
    assert_eq!(lava(&s, &c)["phase"], "exit");
    advance(&mut s, &c, 8);
    assert_eq!(lava(&s, &c)["phase"], "wait");
    assert_eq!(lava(&s, &c)["visible"], false);
    advance(&mut s, &c, 1);
    assert_eq!(lava(&s, &c)["position"], json!([0., 2., 0.]));
    assert_eq!(lava(&s, &c)["phase"], "sign");
}

#[test]
fn switch_waits_retain_the_hidden_sensor_and_only_wait_rechecks_switch_a() {
    let mut d = data(json!({"signal":"on","wait_frames":2}));
    d["switch_areas"] =
        json!([{"id":"switch","signal":"on","position":[10,0,10],"size":[2,2,2],"mode":"hold"}]);
    let c = compile(d);
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(-5., 2., 0.);
    advance(&mut s, &c, 1);
    assert_eq!(s.health, 6);
    assert_eq!(lava(&s, &c)["phase"], "wait_switch");
    assert_eq!(lava(&s, &c)["visible"], false);
    s.position = Vec3::new(10., 0.45, 10.);
    s.velocity = Vec3::ZERO;
    advance(&mut s, &c, 2);
    assert_eq!(lava(&s, &c)["phase"], "sign");
    s.position = Vec3::new(0., 0.45, 10.);
    s.velocity = Vec3::ZERO;
    advance(&mut s, &c, 46);
    assert_eq!(lava(&s, &c)["visible"], true);
}

#[test]
fn hidden_wait_body_uses_fixed_source_radius_and_reference_damage() {
    let c = compile(data(json!({"wait_frames":180})));
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(0., 2., 0.);
    advance(&mut s, &c, 1);
    assert_eq!(s.health, 6);
    assert_eq!(lava(&s, &c)["visible"], false);
    assert!((lava(&s, &c)["radius"].as_f64().unwrap() - 1.2).abs() < 1e-6);
    let mut far = State::new(&c, 0);
    far.position = Vec3::new(1.7, 2., 0.);
    advance(&mut far, &c, 1);
    assert_eq!(far.health, 8);
}

#[test]
fn source_fire_uses_local_up_one_health_and_two_safe_landings() {
    let mut d = data(json!({"source_fire":true,"wait_frames":180}));
    d["spawn"]["position"] = json!([0, 1.0, 0]);
    d["hazards"][0]["lava_prominence"]["path"] = json!([[0, 1, 0], [2, 1, 0]]);
    let c = compile(d);
    let mut s = State::new(&c, 0);
    s.velocity = Vec3::X * 8.0;
    advance(&mut s, &c, 2);
    assert_eq!(s.health, 7);
    assert!(!s.grounded);
    assert!((s.velocity.dot(s.up) - 22.8).abs() < 1e-3);
    assert!(s.velocity.x > 3.0 && s.velocity.z.abs() < 1e-3);
    assert_eq!(s.json(&c)["galaxy_burn"]["phase"], "fire_dance");
    s.position.x += 2.5;
    let mut bounced = false;
    let mut ran = false;
    let mut recovered = false;
    for _ in 0..200 {
        advance(&mut s, &c, 1);
        let burn = &s.json(&c)["galaxy_burn"];
        bounced |= burn["bounced"] == true;
        ran |= burn["phase"] == "fire_run";
        if ran && burn.is_null() {
            recovered = true;
            break;
        }
    }
    assert!(bounced && ran && recovered);
    assert_eq!(s.health, 7);
}

#[test]
fn source_fire_floor_reignites_the_burn() {
    let mut d = data(json!({"source_fire":true,"wait_frames":180}));
    d["spawn"]["position"] = json!([0, 1.0, 0]);
    d["hazards"][0]["lava_prominence"]["path"] = json!([[0, 1, 0], [2, 1, 0]]);
    d["platforms"] = json!([]);
    d["meshes"] = json!([{
        "id":"lava_floor", "vertices":[[-80,0,-80],[80,0,-80],[0,0,80]],
        "triangles":[[0,2,1]], "surfaces":["SURFACE_BURNING"]
    }]);
    let c = compile(d);
    let mut s = State::new(&c, 0);
    advance(&mut s, &c, 2);
    assert_eq!(s.health, 7);
    for _ in 0..100 {
        advance(&mut s, &c, 1);
        if s.health == 6 {
            let burn = &s.json(&c)["galaxy_burn"];
            assert_eq!(burn["phase"], "fire_dance");
            assert_eq!(burn["bounced"], false);
            assert!(s.velocity.dot(s.up) > 20.0);
            return;
        }
    }
    panic!("FireDance never touched the lava floor");
}

#[test]
fn cloned_actor_clock_end_offset_and_endpoint_axes_replay_exactly() {
    let c = compile(data(
        json!({"end_offset":100,"start_direction":[0,1,0],"end_direction":[0,0,1]}),
    ));
    let mut s = State::new(&c, 0);
    advance(&mut s, &c, 47);
    assert!((lava(&s, &c)["position"][1].as_f64().unwrap() + 0.6).abs() < 1e-5);
    let mut copied = s.clone();
    advance(&mut s, &c, 21);
    advance(&mut copied, &c, 21);
    assert_eq!(s.json(&c), copied.json(&c));
    assert_eq!(lava(&State::new(&c, 0), &c)["phase"], "wait");
    // A frozen variant does not advance the source actor frames.
    let mut d = data(json!({}));
    d["variants"] = json!([{"id":"frozen","time_scale":0}]);
    let frozen = CompiledLevel::new(serde_json::from_value(d).unwrap(), "frozen").unwrap();
    let mut stopped = State::new(&frozen, 0);
    let before = lava(&stopped, &frozen);
    advance(&mut stopped, &frozen, 20);
    assert_eq!(lava(&stopped, &frozen), before);
}

#[test]
fn malformed_paths_units_parameters_and_unwritten_signals_are_rejected() {
    for extra in [
        json!({"path":[[0,0,0]]}),
        json!({"path":[[0,0,0],[0,0,0]]}),
        json!({"speed":0}),
        json!({"unit_scale":-1}),
        json!({"signal":"missing"}),
        json!({"start_direction":[0,0,0]}),
        json!({"rail_frames":[]}),
    ] {
        let level: Level = serde_json::from_value(data(extra)).unwrap();
        assert!(CompiledLevel::new(level, "").is_err());
    }
    // Repeated endpoint vertices remain safe and use the nearest nonzero edge.
    compile(data(json!({"path":[[0,2,0],[0,2,0],[2,2,0],[2,2,0]]})));
}

#[test]
fn source_rail_frames_drive_position_and_exit_at_sixty_hertz() {
    let c = compile(data(json!({
        "rail_frames":[[0.1,2,1],[0.2,2,1.5],[0.3,2,2],[0.4,2,2.5]],
    })));
    let mut s = State::new(&c, 0);
    advance(&mut s, &c, 54);
    assert_eq!(lava(&s, &c)["phase"], "rail");
    advance(&mut s, &c, 1);
    let state = lava(&s, &c);
    assert_eq!(state["phase"], "rail");
    assert_eq!(state["step"], 2);
    assert_eq!(state["coordinate"], 40.0);
    assert_eq!(state["position"][2], 1.5);
    let mut copy = s.clone();
    advance(&mut s, &c, 1);
    advance(&mut copy, &c, 1);
    let state = lava(&s, &c);
    assert_eq!(state["phase"], "exit");
    assert_eq!(state["coordinate"], 80.0);
    assert_eq!(state["position"][2], 2.5);
    assert_eq!(state, lava(&copy, &c));
}

#[test]
fn end_offset_starts_exit_early_and_uses_distance_from_the_original_endpoint() {
    let c = compile(data(json!({"end_offset":100,"end_direction":[0,0,1]})));
    let mut s = State::new(&c, 0);
    advance(&mut s, &c, 57);
    let state = lava(&s, &c);
    assert_eq!(state["phase"], "exit");
    assert!((state["position"][0].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!((state["position"][2].as_f64().unwrap() - 0.2).abs() < 1e-5);
    advance(&mut s, &c, 6);
    assert_eq!(lava(&s, &c)["phase"], "exit");
    advance(&mut s, &c, 1);
    assert_eq!(lava(&s, &c)["phase"], "wait");
    assert_eq!(lava(&s, &c)["visible"], false);
}

#[test]
fn bound_launch_and_gravity_road_controls_keep_advancing_the_actor_clock() {
    let base = compile(data(json!({})));
    let mut plain = State::new(&base, 0);
    advance(&mut plain, &base, 47);
    for road in [false, true] {
        let mut document = data(json!({}));
        if road {
            document["gravity_roads"] = json!([{"id":"road","position":[0,0.45,15],"axis":[0,0,1],"length":10,"radius":1,"unit_scale":0.01}]);
        } else {
            document["launchers"] = json!([{"id":"launch","position":[0,0.45,10],"radius":2,"path":[[0,0.45,10],[5,0.45,10]],"flight_seconds":10}]);
        }
        let c = compile(document);
        let mut s = State::new(&c, 0);
        s.step(&c, &[0., 0., 0., 0., 1.]);
        advance(&mut s, &c, 46);
        assert_eq!(lava(&s, &c), lava(&plain, &base));
    }
}

#[test]
fn lava_prominence_triple_clamps_to_three_petari_arcs_and_rotates_at_sixty_hz() {
    let doc = json!({
        "schema_version": 1, "id": "triple", "name": "Triple",
        "physics_profile": "galaxy", "spawn": {"position": [0, 0.45, 0]},
        "bounds": {"min": [-100, -100, -100], "max": [100, 100, 100]},
        "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [100, 1, 100]}],
        "hazards": [{
            "id": "triple_ring",
            "kind": "lava_prominence_triple",
            "position": [0, 0.45, 0],
            "rotation": [0, 0, 0],
            "lava_prominence_triple": {
                "unit_scale": 0.01, "scale_y": 1.0, "rotate_vel": 100.0, "appear_time": 2,
                "source_fire": true
            }
        }]
    });
    let c = compile(doc);
    let mut s = State::new(&c, 0);
    // Appear time = 2 frames at 60 Hz = 1 control -> rotation stays at 0 deg after 1 control.
    advance(&mut s, &c, 1);
    let rot1 = s.json(&c)["lava_prominence_triples"]["triple_ring"]["rotation_y_deg"]
        .as_f64()
        .unwrap();
    assert!(
        rot1.abs() < 1e-4,
        "expected 0 deg during appear_time, got {rot1}"
    );
    // Next control ticks 2 more 60 Hz frames at 100/100 = 1.0 deg/frame -> 2.0 deg.
    advance(&mut s, &c, 1);
    let rot2 = s.json(&c)["lava_prominence_triples"]["triple_ring"]["rotation_y_deg"]
        .as_f64()
        .unwrap();
    assert!((rot2 - 2.0).abs() < 1e-4, "expected 2.0 deg, got {rot2}");

    // Gap at angle 30 deg (in [0, 59.7656]): Mario at radius 19.0 m must NOT be hit.
    let gap_rad = (30.0_f32 + rot2 as f32).to_radians();
    s.position = Vec3::new(19.0 * gap_rad.sin(), 0.45, 19.0 * gap_rad.cos());
    advance(&mut s, &c, 1);
    assert_eq!(s.health, 8, "gap angle 30 deg must not damage Mario");
    assert!(s.json(&c)["galaxy_burn"].is_null());

    // Active arc 1 at angle 95 deg (in [59.7656, 134.2]): Mario at radius 19.0 m MUST trigger FireDance.
    let rot3 = s.json(&c)["lava_prominence_triples"]["triple_ring"]["rotation_y_deg"]
        .as_f64()
        .unwrap() as f32;
    let hit_rad = (95.0 + rot3 + 2.0).to_radians();
    s.position = Vec3::new(19.0 * hit_rad.sin(), 0.45, 19.0 * hit_rad.cos());
    advance(&mut s, &c, 1);
    assert_eq!(s.health, 7, "active arc 95 deg must deal 1 strong-fire hit");
    assert_eq!(s.json(&c)["galaxy_burn"]["phase"], "fire_dance");
}

#[test]
fn electric_rail_inactive_post_push_separates_without_damage_after_disable() {
    let doc = json!({
        "schema_version": 1, "id": "erail_push", "name": "ERailPush",
        "physics_profile": "galaxy", "spawn": {"position": [0, 0.45, 0]},
        "bounds": {"min": [-50, -50, -50], "max": [50, 50, 50]},
        "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [100, 1, 100]}],
        "switch_areas": [{"id": "sw", "signal": "off", "position": [10, 0, 10], "size": [4, 4, 4], "mode": "latch"}],
        "hazards": [{
            "id": "rail",
            "kind": "electric_rail",
            "position": [0, 0.45, 0],
            "electric_rail": {
                "path": [[0, 0.45, 0], [5, 0.45, 0]],
                "posts": [[0, 0.45, 0], [5, 0.45, 0]],
                "layers": 1,
                "radius": 0.3,
                "disable_signal": "off",
                "inactive_post_push": true
            }
        }]
    });
    let c = compile(doc);
    let mut s = State::new(&c, 0);
    // Activate disable switch first so wire turns off.
    s.position = Vec3::new(10.0, 0.45, 10.0);
    advance(&mut s, &c, 2);
    assert_eq!(s.health, 8);
    // Move right next to inactive post at (0, 0.45, 0): must be pushed outside (BODY_RADIUS + 0.35 = 0.80 m) with 0 damage.
    s.position = Vec3::new(0.2, 0.45, 0.0);
    s.velocity = Vec3::new(-2.0, 0.0, 0.0);
    advance(&mut s, &c, 1);
    assert_eq!(
        s.health, 8,
        "inactive post must push without dealing electric damage"
    );
    assert!(
        s.position.distance(Vec3::new(0.0, 0.45, 0.0)) >= 0.79,
        "inactive post must separate player beyond body_radius + 0.35 m, got {:?}",
        s.position
    );
}
