//! Follow a recorded run and write where the enemies of the simulator are after each control.
//!
//! probe_actors LEVEL VARIANT PREROLL < samples.json, as in `tools/route_physics.py`.
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State, BODY_RADIUS},
};
use serde::Deserialize;
use std::io::{self, Write};

#[derive(Deserialize)]
struct Sample {
    feet: Vec3,
    velocity: Vec3,
    up: Vec3,
    grounded: Option<bool>,
    action: [f32; 5],
    #[serde(default)]
    health: Option<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, variant, preroll] = args.as_slice() else {
        return Err("usage: probe_actors LEVEL VARIANT PREROLL < samples.json".into());
    };
    let level = CompiledLevel::new(Level::load(path)?, variant)?;
    let samples: Vec<Sample> = serde_json::from_reader(io::stdin().lock())?;
    let mut state = State::new(&level, 0);
    let follow = |state: &mut State, sample: &Sample| {
        state.position = sample.feet + sample.up * BODY_RADIUS;
        state.velocity = sample.velocity;
        state.up = sample.up;
        state.grounded = sample.grounded.unwrap_or(state.grounded);
        if let Some(health) = sample.health {
            state.health = health.max(1);
            state.max_health = state.max_health.max(health);
        }
        state.terminated = false;
        state.truncated = false;
    };
    let first = samples.first().ok_or("no samples")?;
    for _ in 0..preroll.parse()? {
        follow(&mut state, first);
        state.step(&level, &[0.; 5]);
    }
    let mut out = io::stdout().lock();
    for (index, sample) in samples.iter().enumerate() {
        follow(&mut state, sample);
        let json = state.json(&level);
        let record = serde_json::json!({"index": index, "actors": json["galaxy_actors"]});
        writeln!(out, "{record}")?;
        state.step(&level, &sample.action);
    }
    Ok(())
}
