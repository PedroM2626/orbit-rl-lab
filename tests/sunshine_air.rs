use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, ACTION_DIM, OBS_DIM},
};
use serde_json::{json, Value};

fn document() -> Value {
    json!({"schema_version":1,"id":"air","name":"Sunshine air integration",
        "physics_profile":"sunshine","spawn":{"position":[0,-2,0]},
        "bounds":{"min":[-100,-2000,-100],"max":[100,100,100]},
        "max_steps":20000,"reward":{"idle_steps":0},
        "platforms":[{"id":"bed","position":[0,-1500.5,0],"size":[100,1,100]}],
        "water":[{"id":"sea","depth":2000,"vertices":[[-50,0,-50],[50,0,-50],[0,0,50]],"triangles":[[0,1,2]]}]})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}
fn remaining(s: &State, c: &CompiledLevel) -> f64 {
    s.json(c)["air"]["remaining"].as_f64().unwrap()
}

#[test]
fn air_ticks_once_per_control_and_recovers_when_the_sphere_head_can_breathe() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    let full = remaining(&s, &c);
    assert_eq!(s.json(&c)["air"]["fraction"], 1.0);
    for _ in 0..30 {
        s.step(&c, &[0.; ACTION_DIM]);
    }
    assert_eq!(s.json(&c)["air"]["underwater"], true);
    assert!((remaining(&s, &c) - (full - 0.06)).abs() < 0.0001);
    assert_eq!(s.health, 8);
    s.position = Vec3::new(0., -0.35, 0.);
    s.velocity = Vec3::ZERO;
    for _ in 0..3 {
        s.step(&c, &[0.; ACTION_DIM]);
    }
    assert_eq!(s.json(&c)["air"]["underwater"], false);
    assert!((remaining(&s, &c) - full).abs() < 0.00001);
    assert!(
        s.in_water,
        "air recovery must not require leaving the swimming volume"
    );
}

#[test]
fn damage_underwater_uses_air_while_dry_damage_uses_health() {
    for underwater in [false, true] {
        let mut v = document();
        let y = if underwater { -2.0 } else { 2.0 };
        v["spawn"]["position"] = json!([0, y, 0]);
        v["enemies"] =
            json!([{"id":"hit","kind":"goomba","position":[0,y,0],"radius":1,"health":1}]);
        let c = compile(v);
        let mut s = State::new(&c, 0);
        let full = remaining(&s, &c);
        s.step(&c, &[0.; ACTION_DIM]);
        if underwater {
            assert_eq!(s.health, 8);
            assert!((remaining(&s, &c) - (full - 2.002)).abs() < 0.0001);
        } else {
            assert_eq!(s.health, 6);
            assert_eq!(remaining(&s, &c), full);
        }
        assert!(!s.terminated);
    }
}

#[test]
fn underwater_coin_refills_air_instead_of_health() {
    let mut v = document();
    v["collectibles"] = json!([{"id":"coin","kind":"coin","position":[2,-2,0],"radius":0.2}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    let full = remaining(&s, &c);
    s.health = 4;
    for _ in 0..30 {
        s.step(&c, &[0.; ACTION_DIM]);
    }
    assert!(remaining(&s, &c) < full - 0.05);
    s.position = Vec3::new(2., -2., 0.);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.; ACTION_DIM]);
    assert_eq!(s.coins, 1);
    assert_eq!(s.health, 4);
    assert!((remaining(&s, &c) - (full - 0.002)).abs() < 0.0001);
}

#[test]
fn depleted_air_ends_the_episode_without_fabricating_a_success_or_subtracting_hp() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    let mut last_reward = 0.;
    for _ in 0..4100 {
        last_reward = s.step(&c, &[0., 0., 0., 1., 0.]);
        if s.terminated {
            break;
        }
    }
    assert!(s.terminated && !s.success, "{:?}", s.json(&c));
    assert_eq!(s.health, 8);
    assert_eq!(remaining(&s, &c), 0.0);
    assert!(s.steps > 3900 && s.steps < 4100, "{}", s.steps);
    assert!(last_reward < -4.9);
    let terminal = s.json(&c);
    s.step(&c, &[0.; ACTION_DIM]);
    assert_eq!(terminal, s.json(&c));
}

#[test]
fn drowning_at_a_checkpoint_refills_air_and_counts_one_respawn() {
    let mut v = document();
    v["waypoints"] =
        json!([{"id":"checkpoint","position":[0,-2,0],"radius":1,"respawn":true,"ordered":false}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    let full = remaining(&s, &c);
    for _ in 0..4100 {
        s.step(&c, &[0., 0., 0., 1., 0.]);
        if s.deaths > 0 {
            break;
        }
    }
    assert_eq!(s.deaths, 1);
    assert!(!s.terminated && !s.success);
    assert_eq!(s.health, 8);
    assert!(remaining(&s, &c) > full - 0.01);
    assert!(s.position.distance(Vec3::new(0., -2., 0.)) < 0.1);
}

#[test]
fn snapshot_restores_air_and_non_sunshine_profiles_keep_their_existing_contract() {
    let mut b = Batch::new(serde_json::from_value(document()).unwrap(), "", 2, 0).unwrap();
    let mut obs = vec![0.; OBS_DIM * 2];
    let mut reward = [0.; 2];
    let mut term = [0; 2];
    let mut trunc = [0; 2];
    let actions = [0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
    for _ in 0..30 {
        b.step(&actions, &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let saved = b.snapshot(0).unwrap();
    for _ in 0..60 {
        b.step(&actions, &mut obs, &mut reward, &mut term, &mut trunc);
    }
    let end = b.states[0].json(&b.compiled);
    b.restore(&saved, None, &mut obs).unwrap();
    for _ in 0..60 {
        b.step(&actions, &mut obs, &mut reward, &mut term, &mut trunc);
    }
    assert_eq!(b.states[0].json(&b.compiled), end);
    assert_eq!(b.states[1].json(&b.compiled), end);
    let mut v = document();
    v["physics_profile"] = json!("mario64");
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; ACTION_DIM]);
    }
    assert!(s.json(&c).get("air").is_none());
    assert_eq!(s.health, 8);
    assert!(!s.terminated);
}
