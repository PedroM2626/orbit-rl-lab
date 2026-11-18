use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

fn course(attack: &str) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version":1,"id":"crystals","name":"Crystal switch",
        "physics_profile":"galaxy","spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-20,-10,-20],"max":[20,20,20]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[30,1,30]}],
        "breakables":[{"id":"cage","kind":"crystal","position":[1,1,0],"size":[1,2,1],"attack":attack,"break_signal":"zone:55"}],
        "collectibles":[{"id":"coin","kind":"coin","position":[10,1,0],"spawn":{"trigger":"breakable","source":"cage","at":"authored"}}],
        "meshes":[{"id":"cage_wall","position":[0,0,0],"vertices":[[0.5,0,-1],[0.5,2,-1],[0.5,2,1],[0.5,0,1]],"triangles":[[0,1,2],[0,2,3]],"block_signal":"zone:55"}],
        "signal_logic":[{"id":"relay","kind":"follow","input":"zone:55","output":"released"}]
    })).unwrap();
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn spin_breaks_the_crystal_releases_contents_and_latches_the_original_signal() {
    let c = course("spin");
    let mut s = State::new(&c, 0);
    assert!(!s.collectible_spawned[0]);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(s.broken_breakables[0]);
    assert!(s.collectible_spawned[0]);
    let output = c.signal_names.iter().position(|n| n == "released").unwrap();
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.signals[output]);
    // The original mesh is absent, rather than an invisible wall after breaking.
    s.position = Vec3::new(0., 0.45, 0.);
    s.velocity = Vec3::ZERO;
    for _ in 0..10 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(s.position.x > 0.7);
    let restored = s.clone();
    assert!(restored.broken_breakables[0] && restored.signals[output]);
    let reset = State::new(&c, 0);
    assert!(!reset.broken_breakables[0] && !reset.signals[output]);
}

#[test]
fn spin_does_not_break_a_ground_pound_only_box_or_distant_crystal() {
    let c = course("ground_pound");
    let mut s = State::new(&c, 0);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(!s.broken_breakables[0]);
    let c = course("any");
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(-6., 0.45, 0.);
    s.step(&c, &[0., 0., 0., 0., 1.]);
    assert!(!s.broken_breakables[0]);
}
