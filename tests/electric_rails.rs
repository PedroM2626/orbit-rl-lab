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
    ] {
        let level: Level = serde_json::from_value(json!({"schema_version":1,"id":"bad","name":"Bad","spawn":{"position":[0,1,0]},"bounds":{"min":[-10,-10,-10],"max":[10,10,10]},
            "hazards":[{"id":"rail","kind":"electric_rail","position":[0,0,0],"electric_rail":spec}]})).unwrap();
        assert!(level.validate().is_err());
    }
}
