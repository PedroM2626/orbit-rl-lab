use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn fixture(extra: Value) -> CompiledLevel {
    let mut level = json!({"schema_version":1,"id":"rails","name":"Electric rails","physics_profile":"galaxy",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-30,-10,-30],"max":[30,30,30]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[60,1,60]}],
        "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],
            "electric_rail":{"path":[[-4,0.45,0],[4,0.45,0]]}}]});
    for (key, value) in extra.as_object().unwrap() {
        level[key] = value.clone();
    }
    CompiledLevel::new(serde_json::from_value(level).unwrap(), "").unwrap()
}

#[test]
fn a_standing_player_is_shocked_but_a_squat_avoids_the_wire() {
    let c = fixture(json!({}));
    let mut standing = State::new(&c, 0);
    standing.step(&c, &[0.; 5]);
    assert_eq!(standing.health, 6);
    let mut squat = State::new(&c, 0);
    squat.step(&c, &[0., 0., 0., 1., 0.]);
    assert_eq!(squat.health, 8);
    assert!(!squat.done());
    assert_eq!(
        squat.json(&c)["hazard_segments"]["rail"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn posts_still_shock_a_squatting_player_and_layers_follow_the_up_axis() {
    let c = fixture(
        json!({"hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],
        "electric_rail":{"path":[[-4,-1.55,0],[4,-1.55,0]],"layers":3,"posts":[[0,-1.55,0]]}}]}),
    );
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 1., 0.]);
    assert_eq!(s.health, 6);
    let c = fixture(
        json!({"hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],
        "electric_rail":{"path":[[-1,0.45,-4],[-1,0.45,4]],"layers":2,"up":[1,0,0]}}]}),
    );
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.health, 6);
}

#[test]
fn switch_a_disables_a_rail_for_the_rest_of_the_episode() {
    let c = fixture(
        json!({"switch_areas":[{"id":"off","signal":"off","position":[10,0,0],"size":[2,2,2],"mode":"hold"}],
        "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],
            "electric_rail":{"path":[[-4,0.45,0],[4,0.45,0]],"disable_signal":"off"}}]}),
    );
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(10., 0.45, 0.);
    s.step(&c, &[0.; 5]);
    s.position = Vec3::new(0., 0.45, 0.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; 5]);
    assert_eq!(s.health, 8);
    assert_eq!(s.json(&c)["hazard_segments"], json!({}));
}

#[test]
fn invalid_rail_parameters_and_unwritten_switches_are_rejected() {
    for spec in [
        json!({"path":[[0,0,0]]}),
        json!({"path":[[0,0,0],[1,0,0]],"layers":0}),
        json!({"path":[[0,0,0],[1,0,0]],"disable_signal":"unknown"}),
        json!({"path":[[0,0,0],[1,0,0]],"up":[0,1,0],"gravity_origin":[0,0,0]}),
    ] {
        let level: Level = serde_json::from_value(json!({"schema_version":1,"id":"bad","name":"Bad","spawn":{"position":[0,1,0]},"bounds":{"min":[-10,-10,-10],"max":[10,10,10]},
            "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],"electric_rail":spec}]})).unwrap();
        assert!(level.validate().is_err());
    }
}

#[test]
fn a_frozen_gravity_origin_is_not_the_player_or_wire_sample_point() {
    let c = fixture(json!({
        "gravity_fields":[{"id":"side","kind":"uniform","center":[10,0,0],"radius":1,"vector":[-25,0,0]}],
        "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],
            "electric_rail":{"path":[[-4,0.45,0],[4,0.45,0]],"posts":[[-4,0.45,0]],
                "layers":2,"gravity_origin":[10,0,0]}}]
    }));
    let s = State::new(&c, 0);
    assert_eq!(s.up, Vec3::Y);
    let segments = &s.hazard_segment_list(&c)[0].1;
    assert_eq!(segments[2].0, Vec3::new(-3., 0.45, 0.));
    assert_eq!(segments[2].1, Vec3::new(5., 0.45, 0.));
    assert_eq!(segments[3].0, Vec3::new(-3., 0.45, 0.));
}

fn changing_gravity(frozen: bool) -> CompiledLevel {
    let mut rail = json!({"path":[[-4,0.45,10],[4,0.45,10]],"posts":[[-4,0.45,10]],"layers":2});
    if frozen {
        rail["gravity_origin"] = json!([0, 0, 10]);
    }
    fixture(json!({
        "switch_areas":[{"id":"turn","signal":"turn","position":[0,0,0],"size":[2,3,2],"mode":"latch"}],
        "gravity_fields":[{"id":"side","kind":"uniform","region_shape":"unlimited","radius":1,
            "vector":[-25,0,0],"require_signal":"turn"}],
        "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,10],"electric_rail":rail}]
    }))
}

#[test]
fn frozen_wires_and_all_endpoint_layers_retain_their_initial_axes_after_a_switch() {
    for frozen in [false, true] {
        let c = changing_gravity(frozen);
        let mut s = State::new(&c, 0);
        let initial = s.hazard_segment_list(&c);
        s.step(&c, &[0.; 5]);
        assert!(s.signals.iter().any(|&on| on));
        let segments = s.hazard_segment_list(&c);
        let wire = &segments[0].1[2];
        let post = &segments[0].1[3];
        if frozen {
            assert_eq!(wire.0, initial[0].1[2].0);
            assert_eq!(wire.1, initial[0].1[2].1);
        } else {
            assert_eq!(wire.0, Vec3::new(-3., 0.45, 10.));
        }
        assert_eq!(post.0, initial[0].1[3].0);
        assert_eq!(post.1, post.0);
        let restored = s.clone();
        assert_eq!(restored.hazard_segment_list(&c), segments);
        assert_eq!(State::new(&c, 1).hazard_segment_list(&c), initial);
    }
}

#[test]
fn an_endpoint_still_damages_at_its_original_position_after_gravity_changes() {
    let c = changing_gravity(false);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 5]);
    s.position = Vec3::new(-4., 1.45, 10.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; 5]);
    assert_eq!(
        s.health, 6,
        "the fixed endpoint is present although the wire layer turns"
    );
}

/// Rules of the game's shock with the rail 3 m ahead of him.
fn shocking() -> CompiledLevel {
    fixture(json!({
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "player_physics": {"max_health": 3, "galaxy_air": {"frame_law": {}}, "galaxy_wall": {},
            "galaxy_shock": {}, "galaxy_jump": {}, "air_gravity_scale": 32.4 / 28.0},
        "hazards": [{"id": "rail", "kind": "electric_rail", "position": [0, 0, 0],
            "electric_rail": {"path": [[3.0, 0.45, -4.0], [3.0, 0.45, 4.0]]}}]}))
}
const RUN: [f32; 5] = [1., 0., 0., 0., 0.];

#[test]
fn the_shock_of_the_game_holds_him_on_the_floor_and_then_moves_him_back() {
    let c = shocking();
    let mut s = State::new(&c, 0);
    while s.health == 3 {
        s.step(&c, &RUN);
    }
    assert_eq!(s.health, 2);
    let mut moves = Vec::new();
    for _ in 0..60 {
        let x = s.position.x;
        s.step(&c, &[1., 0., 1., 0., 1.]);
        moves.push(s.position.x - x);
    }
    let still = moves.iter().take_while(|d| d.abs() < 1e-4).count();
    assert!((29..=30).contains(&still), "{still}");
    // Fifteen controls back at 3 units per frame, whatever he presses.
    for d in &moves[still + 1..still + 14] {
        assert!((d + 0.06).abs() < 1e-3, "{d}");
    }
    assert!(moves[still + 17] > -1e-3);
    assert_eq!(s.health, 2);
}

#[test]
fn the_shock_of_the_game_holds_him_in_the_air_and_then_drops_him() {
    let c = shocking();
    let mut s = State::new(&c, 0);
    s.position = [2.0, 1.2, 0.0].into();
    s.velocity = [8.0, 0.0, 0.0].into();
    s.grounded = false;
    while s.health == 3 {
        s.step(&c, &RUN);
    }
    let place = s.position;
    let still = (0..60)
        .take_while(|_| {
            s.step(&c, &[0.; 5]);
            s.position.distance(place) < 0.02
        })
        .count();
    assert!((34..=35).contains(&still), "{still}");
    assert!(s.position.x < place.x && !s.grounded);
    // Still over the wire, but safe for two seconds.
    for _ in 0..25 {
        s.step(&c, &RUN);
    }
    assert_eq!(s.health, 2);
}
