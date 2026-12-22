//! The random departures of `player_physics.galaxy_stray`, for training only.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

fn floor(stray: f32) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "stray", "name": "Stray",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.5, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "platforms": [
            {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [120.0, 1.0, 120.0]}],
        "player_physics": {"galaxy_stray": stray}
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}
fn runs_to(stray: f32, seed: u64) -> [f32; 3] {
    let c = floor(stray);
    let mut s = State::new(&c, seed);
    for _ in 0..40 {
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    s.position.into()
}

#[test]
fn only_training_runs_stray() {
    let measured = runs_to(0.0, 0);
    assert_eq!(runs_to(0.0, 9), measured);
    // Routes are replayed with seed 0, which keeps the rules as they are.
    assert_eq!(runs_to(1.0, 0), measured);
    let strayed = runs_to(1.0, 9);
    assert_ne!(strayed, measured);
    assert_eq!(runs_to(1.0, 9), strayed);
    assert_ne!(runs_to(1.0, 10), strayed);
    for seed in 1..40 {
        let end = runs_to(1.0, seed);
        let off = (0..3)
            .map(|k| (end[k] - measured[k]).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(off < 3.0, "seed {seed}: {off}");
    }
}
