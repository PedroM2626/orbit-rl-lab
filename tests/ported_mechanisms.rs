use glam::{Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State, OBS_DIM},
};
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({"schema_version":1,"id":"mechanisms","name":"Ported mechanism runtime",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-100,-100,-100],"max":[100,100,100]},
        "max_steps":3000})
}
fn mesh(motion: Value) -> Value {
    json!({"id":"floor","vertices":[[-20,0,-20],[20,0,-20],[20,0,20],[-20,0,20]],
        "triangles":[[0,2,1],[0,3,2]],"motion":motion})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn ttc_elevator_carries_the_character_and_exposes_its_current_rate() {
    let mut v = fixture();
    v["meshes"] = json!([mesh(
        json!({"kind":"rotate","axis":[0,1,0],"speed":0,"amplitude":5,
        "ttc":{"actor":"elevator","clock":"slow","scale":0.01}})
    )]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    assert!(
        s.grounded && s.position.y > 2.1 && s.position.y < 2.4,
        "{:?}",
        s.position
    );
    let mut obs = [0.; OBS_DIM];
    s.observe(&c, &mut obs);
    assert!((obs[57] - 0.18).abs() < 1e-4);
    let mut clone = s.clone();
    for _ in 0..180 {
        assert_eq!(s.step(&c, &[0.; 5]), clone.step(&c, &[0.; 5]));
    }
    assert_eq!(s.json(&c), clone.json(&c));
}

#[test]
fn seeded_random_ttc_poses_and_rng_survive_snapshot_cloning() {
    let mut v = fixture();
    v["platforms"] = json!([{"id":"static","position":[0,-0.5,0],"size":[20,1,20]}]);
    let mut meshes = vec![];
    for (n, actor) in ["cog", "spinner", "pendulum", "moving_bar", "treadmill"]
        .iter()
        .enumerate()
    {
        let mut m = mesh(
            json!({"kind":"rotate","axis":[0,1,0],"amplitude":5,"speed":0,
            "ttc":{"actor":actor,"clock":"random","scale":0.01}}),
        );
        m["id"] = json!(format!("part{n}"));
        m["position"] = json!([50, 20, 0]);
        meshes.push(m);
    }
    v["meshes"] = json!(meshes);
    let c = compile(v);
    let mut s = State::new(&c, 91);
    for _ in 0..230 {
        s.step(&c, &[0.; 5]);
    }
    let mut clone = s.clone();
    for _ in 0..300 {
        assert_eq!(s.step(&c, &[0.; 5]), clone.step(&c, &[0.; 5]));
        assert_eq!(s.json(&c)["mesh_poses"], clone.json(&c)["mesh_poses"]);
    }
    let mut other = State::new(&c, 92);
    for _ in 0..530 {
        other.step(&c, &[0.; 5]);
    }
    assert_ne!(s.json(&c)["mesh_poses"], other.json(&c)["mesh_poses"]);
}

#[test]
fn assembly_uses_home_orientation_and_cached_float_then_assembles_and_returns() {
    let mut v = fixture();
    v["physics_profile"] = json!("galaxy");
    v["platforms"] = json!([{"id":"ground","position":[0,-1,0],"size":[80,1,80]}]);
    v["spawn"] = json!({"position":[25,0.45,0]});
    let mut m = mesh(Value::Null);
    m.as_object_mut().unwrap().remove("motion");
    m["position"] = json!([0, 4, 0]);
    m["assembly"] = json!({"home_offset":[10,0,0],"home_rotation":[0,1.5707964,0],
        "float_speed":0.10471976,"float_unit":0.01,"float_axis":[0,-1,0],
        "search_distance":5,"step_seconds":0.5});
    v["meshes"] = json!([m]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    let initial = s.json(&c)["mesh_poses"]["floor"].clone();
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    let idle = s.json(&c)["mesh_poses"]["floor"].clone();
    assert_eq!(idle["position"][0], json!(10.));
    assert!(
        (idle["position"][1].as_f64().unwrap()
            - (4.0
                - (0..60)
                    .map(|i| (i as f64).to_radians().sin() * 0.01)
                    .sum::<f64>()))
        .abs()
            < 0.03
    );
    assert_ne!(initial["rotation"], idle["rotation"]);
    s.position = Vec3::new(0., 3., 0.);
    s.velocity = Vec3::ZERO;
    let mut copy = s.clone();
    for _ in 0..20 {
        s.step(&c, &[0.; 5]);
        copy.step(&c, &[0.; 5]);
    }
    assert_eq!(s.json(&c), copy.json(&c));
    let assembled = s.json(&c)["mesh_poses"]["floor"].clone();
    assert_eq!(assembled["position"], json!([0., 4., 0.]));
    let q: Quat = serde_json::from_value(assembled["rotation"].clone()).unwrap();
    assert!(q.dot(Quat::IDENTITY).abs() > 0.9999);
    s.position = Vec3::new(25., 0.45, 0.);
    s.velocity = Vec3::ZERO;
    for _ in 0..20 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.json(&c)["mesh_poses"]["floor"]["position"][0], json!(10.));
}
